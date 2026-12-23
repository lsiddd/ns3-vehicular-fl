// SPDX-License-Identifier: GPL-2.0-only

#include "fl-ipc-backend.h"
#include "fl-radio.h"

#include "ns3/applications-module.h"
#include "ns3/command-line.h"
#include "ns3/config.h"
#include "ns3/data-rate.h"
#include "ns3/double.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/string.h"
#include "ns3/uinteger.h"

#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace ns3;

namespace
{

constexpr uint16_t FL_PORT = 5042;       //!< TCP service port.
constexpr uint16_t UPLINK_PORT = 5043;   //!< Background UDP port at the edge.
constexpr uint16_t DOWNLINK_PORT = 5044; //!< Background UDP port at each UE.

/**
 * @param values Normalized JSON settings.
 * @param key Time in integer nanoseconds.
 * @return ns-3 time.
 */
Time
ReadTime(const FlJson& values, const char* key)
{
    return NanoSeconds(values.at(key).get<int64_t>());
}

/**
 * Load schedule, model schema and per-vehicle work budgets.
 * @param manifest Resolved experiment configuration.
 * @return Application settings.
 */
FlSettings
ReadSettings(const FlJson& manifest)
{
    const auto& config = manifest.at("simulation");
    const auto& model = manifest.at("model");
    FlSettings settings{ReadTime(config, "start_ns"),
                        ReadTime(config, "period_ns"),
                        ReadTime(config, "check_in_ns"),
                        ReadTime(config, "deadline_ns"),
                        FlUint(config, "rounds"),
                        FlUint(config, "target"),
                        FlUint(config, "quorum"),
                        FlUint(model, "bytes"),
                        model.at("schema"),
                        {}};
    for (const auto& vehicle : manifest.at("vehicles"))
    {
        if (vehicle.at("client").get<bool>())
        {
            settings.jobs.emplace(
                FlUint(vehicle, "id"),
                FlTrainingJob{FlUint(vehicle, "samples"), ReadTime(vehicle, "compute_ns")});
        }
    }
    const auto duration = ReadTime(config, "duration_ns");
    if (!settings.rounds || !settings.target || !settings.quorum ||
        settings.quorum > settings.target || !settings.modelBytes ||
        settings.modelBytes > FL_MAX_MODEL_BYTES || settings.start < Seconds(0) ||
        settings.checkIn <= Seconds(0) || settings.deadline <= settings.checkIn ||
        settings.period <= settings.deadline ||
        duration <= settings.Open(settings.rounds) + settings.deadline || settings.jobs.empty())
    {
        throw std::invalid_argument("Invalid simulation timing, cohort or model settings");
    }
    return settings;
}

/**
 * Install a constant-position node at each configured cell site.
 * @param sites Station coordinates in metres.
 * @return Base station nodes.
 */
NodeContainer
InstallStations(const FlJson& sites)
{
    NodeContainer stations;
    stations.Create(sites.size());
    for (uint32_t index = 0; index < stations.GetN(); ++index)
    {
        auto mobility = CreateObject<ConstantPositionMobilityModel>();
        const auto& site = sites.at(index);
        mobility->SetPosition(Vector(site.at(0), site.at(1), site.at(2)));
        stations.Get(index)->AggregateObject(mobility);
    }
    return stations;
}

/**
 * Install the imported vehicle trajectories and preserve trace order.
 * @param tracks Vehicle traces from the manifest.
 * @return Nodes and corresponding vehicle IDs.
 */
std::pair<NodeContainer, std::vector<uint32_t>>
InstallVehicles(const FlJson& tracks)
{
    NodeContainer vehicles;
    vehicles.Create(tracks.size());
    std::vector<uint32_t> ids;
    for (uint32_t index = 0; index < vehicles.GetN(); ++index)
    {
        const auto& track = tracks.at(index);
        auto mobility = CreateObject<WaypointMobilityModel>();
        for (const auto& point : track.at("waypoints"))
        {
            mobility->AddWaypoint(Waypoint(NanoSeconds(point.at(0).get<int64_t>()),
                                           Vector(point.at(1), point.at(2), 1.5)));
        }
        vehicles.Get(index)->AggregateObject(mobility);
        ids.push_back(FlUint(track, "id"));
    }
    return {vehicles, ids};
}

/**
 * Install the wired connection from the packet gateway to the edge host.
 * @param network Backhaul profile.
 * @param pgw Packet gateway.
 * @param edge Edge server node.
 * @return Edge server address.
 */
Ipv4Address
InstallBackhaul(const FlJson& network, Ptr<Node> pgw, Ptr<Node> edge)
{
    PointToPointHelper link;
    link.SetDeviceAttribute("DataRate", StringValue(network.at("backhaul_rate")));
    link.SetDeviceAttribute("Mtu", UintegerValue(1500));
    link.SetChannelAttribute(
        "Delay",
        TimeValue(NanoSeconds(std::llround(network.at("backhaul_ms").get<double>() * 1e6))));
    link.SetQueue("ns3::DropTailQueue", "MaxSize", StringValue(network.at("backhaul_queue")));
    Ipv4AddressHelper addresses;
    addresses.SetBase("10.20.0.0", "255.255.255.0");
    auto endpoints = addresses.Assign(link.Install(pgw, edge));
    Ipv4StaticRoutingHelper routing;
    routing.GetStaticRouting(edge->GetObject<Ipv4>())
        ->AddNetworkRouteTo(Ipv4Address("7.0.0.0"),
                            Ipv4Mask("255.0.0.0"),
                            endpoints.GetAddress(0),
                            endpoints.Get(1).second);
    return endpoints.GetAddress(1);
}

/**
 * Run a bursty best-effort UDP flow over the same radio and backhaul as FL.
 * @param source Source node.
 * @param target Destination address.
 * @param port Destination port.
 * @param rate Sending rate during bursts.
 * @param stream First random stream for the traffic source.
 * @param enter Application start time.
 * @param exit Application stop time.
 */
void
InstallBackground(Ptr<Node> source,
                  Ipv4Address target,
                  uint16_t port,
                  const std::string& rate,
                  int64_t stream,
                  Time enter,
                  Time exit)
{
    if (enter >= exit || DataRate(rate).GetBitRate() == 0)
    {
        return;
    }
    OnOffHelper onOff("ns3::UdpSocketFactory", InetSocketAddress(target, port));
    onOff.SetAttribute("DataRate", StringValue(rate));
    onOff.SetAttribute("PacketSize", UintegerValue(1200));
    onOff.SetAttribute("OnTime", StringValue("ns3::UniformRandomVariable[Min=0.5|Max=1.5]"));
    onOff.SetAttribute("OffTime", StringValue("ns3::UniformRandomVariable[Min=0.5|Max=2.5]"));
    auto sourceApp = onOff.Install(source);
    DynamicCast<OnOffApplication>(sourceApp.Get(0))->AssignStreams(stream);
    sourceApp.Start(enter);
    sourceApp.Stop(exit);
}

/**
 * Write end-host flow statistics, including IP-layer traffic and delay.
 * @param path Destination CSV file.
 * @param monitor Flow monitor installed on the experiment endpoints.
 * @param classifier IPv4 flow classifier.
 * @param edge Edge server address.
 */
void
WriteFlows(const std::filesystem::path& path,
           Ptr<FlowMonitor> monitor,
           Ptr<Ipv4FlowClassifier> classifier,
           Ipv4Address edge)
{
    std::ofstream file(path);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << "kind,direction,source,destination,source_port,destination_port,tx_packets,rx_packets,"
            "tx_ip_bytes,rx_ip_bytes,delay_sum_ns,first_tx_ns,last_rx_ns\n";
    for (const auto& [id, stats] : monitor->GetFlowStats())
    {
        const auto flow = classifier->FindFlow(id);
        const bool fl =
            flow.protocol == 6 && (flow.sourcePort == FL_PORT || flow.destinationPort == FL_PORT);
        const bool background = flow.protocol == 17 && (flow.destinationPort == UPLINK_PORT ||
                                                        flow.destinationPort == DOWNLINK_PORT);
        if (fl || background)
        {
            file << (fl ? "fl" : "background") << ',' << (flow.sourceAddress == edge ? "dl" : "ul")
                 << ',' << flow.sourceAddress << ',' << flow.destinationAddress << ','
                 << flow.sourcePort << ',' << flow.destinationPort << ',' << stats.txPackets << ','
                 << stats.rxPackets << ',' << stats.txBytes << ',' << stats.rxBytes << ','
                 << stats.delaySum.GetNanoSeconds() << ','
                 << stats.timeFirstTxPacket.GetNanoSeconds() << ','
                 << stats.timeLastRxPacket.GetNanoSeconds() << '\n';
        }
    }
}

/**
 * Build and run a single radio profile against the supplied training process.
 * @param manifest Resolved experiment configuration.
 * @param socketPath Training backend's Unix socket.
 * @param output Directory for simulation results.
 */
void
Run(const FlJson& manifest, const std::string& socketPath, const std::filesystem::path& output)
{
    auto settings = ReadSettings(manifest);
    const auto stop = ReadTime(manifest.at("simulation"), "duration_ns");
    RngSeedManager::SetSeed(FlUint(manifest, "seed"));
    RngSeedManager::SetRun(1);
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", TypeIdValue(TcpCubic::GetTypeId()));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1400));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(128 * 1024));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(256 * 1024));
    Config::SetDefault("ns3::TcpSocket::ConnTimeout", TimeValue(MilliSeconds(250)));
    Config::SetDefault("ns3::TcpSocket::ConnCount", UintegerValue(3));
    const auto timeout =
        manifest.contains("ipc_timeout_s") ? FlUint(manifest, "ipc_timeout_s") : 600;
    const bool background = manifest.contains("workers") && FlUint(manifest, "workers") > 0;
    FlIpcBackend backend(socketPath, std::chrono::seconds(timeout), background);
    std::ofstream events(output / "events.jsonl");
    events.exceptions(std::ios::badbit | std::ios::failbit);
    const FlTrace trace = [&events](FlJson event) {
        event["time_ns"] = Simulator::Now().GetNanoSeconds();
        events << event.dump() << '\n';
        if (event["event"] == "round_closed" || event["event"] == "progress")
        {
            events.flush();
        }
    };
    try
    {
        const auto& tracks = manifest.at("vehicles");
        const auto& network = manifest.at("network");
        const auto& traffic = manifest.at("traffic");
        auto stations = InstallStations(manifest.at("sites"));
        auto [vehicles, ids] = InstallVehicles(tracks);
        NodeContainer edge;
        edge.Create(1);
        InternetStackHelper internet;
        internet.Install(vehicles);
        internet.Install(edge);
        internet.AssignStreams(edge, 1000);
        internet.AssignStreams(vehicles, 2000);
        auto access =
            InstallFlAccess(manifest.at("rat"), network, stations, vehicles, ids, stop, trace);
        const auto edgeIp = InstallBackhaul(network, access.pgw, edge.Get(0));
        Ipv4StaticRoutingHelper routing;
        auto server = CreateObject<FlServer>();
        server->Configure(FL_PORT, settings, backend, trace);
        edge.Get(0)->AddApplication(server);
        server->SetStopTime(stop);
        PacketSinkHelper uplink("ns3::UdpSocketFactory",
                                InetSocketAddress(Ipv4Address::GetAny(), UPLINK_PORT));
        uplink.Install(edge.Get(0));

        for (uint32_t index = 0; index < vehicles.GetN(); ++index)
        {
            const auto& track = tracks.at(index);
            const auto enter = ReadTime(track, "start_ns");
            const auto leave = ReadTime(track, "end_ns");
            const auto attach = track.contains("attach_ns") ? ReadTime(track, "attach_ns") : enter;
            const uint32_t id = ids[index];
            const auto node = vehicles.Get(index);
            const auto ipv4 = node->GetObject<Ipv4>();
            routing.GetStaticRouting(ipv4)->SetDefaultRoute(
                access.defaultGateway,
                ipv4->GetInterfaceForDevice(access.devices.Get(index)));
            Simulator::Schedule(enter, [id, &trace]() {
                trace({{"event", "vehicle_enter"}, {"vehicle", id}});
            });
            if (attach < leave)
            {
                Simulator::Schedule(attach, [enterUe = access.enter, index, id, &trace]() {
                    trace({{"event", "radio_attach"}, {"vehicle", id}});
                    enterUe(index);
                });
            }
            if (track.at("client").get<bool>())
            {
                auto client = CreateObject<FlVehicle>();
                client->Configure(id, edgeIp, FL_PORT, settings, backend, trace);
                node->AddApplication(client);
                client->SetStartTime(enter);
                client->SetStopTime(leave);
            }
            else
            {
                PacketSinkHelper downlink("ns3::UdpSocketFactory",
                                          InetSocketAddress(Ipv4Address::GetAny(), DOWNLINK_PORT));
                auto sink = downlink.Install(node);
                sink.Start(enter);
                sink.Stop(leave);
                const auto begin = enter + MilliSeconds(350);
                InstallBackground(node,
                                  edgeIp,
                                  UPLINK_PORT,
                                  traffic.at("uplink_rate"),
                                  50000 + 4 * id,
                                  begin,
                                  leave);
                InstallBackground(edge.Get(0),
                                  access.interfaces.GetAddress(index),
                                  DOWNLINK_PORT,
                                  traffic.at("downlink_rate"),
                                  50002 + 4 * id,
                                  begin,
                                  leave);
            }
            if (leave < stop)
            {
                Simulator::Schedule(leave,
                                    [leaveUe = access.leave, index, id, attach, leave, &trace]() {
                                        trace({{"event", "vehicle_exit"}, {"vehicle", id}});
                                        if (attach < leave)
                                        {
                                            leaveUe(index);
                                        }
                                    });
            }
        }

        FlowMonitorHelper flowHelper;
        auto monitor = flowHelper.Install(vehicles);
        flowHelper.Install(edge);
        for (Time tick = Seconds(60); tick < stop; tick += Seconds(60))
        {
            Simulator::Schedule(tick, [&trace]() { trace({{"event", "progress"}}); });
        }
        Simulator::Stop(stop);
        Simulator::Run();
        WriteFlows(output / "flows.csv",
                   monitor,
                   DynamicCast<Ipv4FlowClassifier>(flowHelper.GetClassifier()),
                   edgeIp);
        Simulator::Destroy();
    }
    catch (...)
    {
        Simulator::Destroy();
        throw;
    }
}

} // namespace

/**
 * @param argc Command-line argument count.
 * @param argv Command-line arguments.
 * @return Process exit status.
 */
int
main(int argc, char* argv[])
{
    std::string configPath;
    std::string socketPath;
    std::string output;
    CommandLine cmd(__FILE__);
    cmd.AddValue("config", "Resolved JSON manifest produced by vehicular-fl run", configPath);
    cmd.AddValue("worker", "Private training socket", socketPath);
    cmd.AddValue("output", "Existing directory for simulation output", output);
    cmd.Parse(argc, argv);
    if (argc == 1)
    {
        std::cout << "Use vehicular-fl run to start the training process and this scenario.\n";
        return 0;
    }
    try
    {
        if (configPath.empty() || socketPath.empty() || !std::filesystem::is_directory(output))
        {
            throw std::invalid_argument(
                "Pass --config, --worker and an existing --output directory");
        }
        std::signal(SIGPIPE, SIG_IGN);
        std::ifstream input(configPath);
        const auto manifest = FlJson::parse(input);
        Run(manifest, socketPath, output);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "vehicular-fl-sim: " << error.what() << '\n';
        return 1;
    }
}
