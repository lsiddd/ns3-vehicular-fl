// SPDX-License-Identifier: GPL-2.0-only
#include "fl-radio.h"

#include "ns3/antenna-module.h"
#include "ns3/config.h"
#include "ns3/lte-module.h"
#include "ns3/propagation-module.h"
#include "ns3/simulator.h"
#include "ns3/spectrum-module.h"

#ifdef NS3_VEHICULAR_FL_NR
#include "ns3/nr-module.h"
#endif

#include <cmath>
#include <functional>
#include <stdexcept>

namespace ns3
{
namespace
{

/**
 * Write an RRC event for the originating vehicle.
 * @param trace Event sink.
 * @param id Stable vehicle ID.
 * @param event RRC event name.
 * @param imsi Subscriber identifier in the radio model.
 * @param cell Reported cell ID.
 * @param rnti Radio identifier in the cell.
 */
void
RadioEvent(const FlTrace* trace,
           uint32_t id,
           const char* event,
           uint64_t imsi,
           uint16_t cell,
           uint16_t rnti)
{
    (*trace)({{"event", event}, {"vehicle", id}, {"imsi", imsi}, {"cell", cell}, {"rnti", rnti}});
}

/**
 * Record the source and requested target of an RRC handover.
 * @param trace Event sink.
 * @param id Stable vehicle ID.
 * @param imsi Subscriber identifier in the radio model.
 * @param cell Source cell ID.
 * @param rnti Radio identifier in the source cell.
 * @param target Target cell ID.
 */
void
HandoverStart(const FlTrace* trace,
              uint32_t id,
              uint64_t imsi,
              uint16_t cell,
              uint16_t rnti,
              uint16_t target)
{
    (*trace)({{"event", "handover_start"},
              {"vehicle", id},
              {"imsi", imsi},
              {"cell", cell},
              {"rnti", rnti},
              {"target_cell", target}});
}

/**
 * Connect the common RRC traces to a vehicle identifier.
 * @param rrc Vehicle RRC object.
 * @param id Stable vehicle ID.
 * @param trace Event sink.
 */
void
ConnectRrcTraces(Ptr<Object> rrc, uint32_t id, const FlTrace& trace)
{
    rrc->TraceConnectWithoutContext("ConnectionEstablished",
                                    MakeBoundCallback(&RadioEvent, &trace, id, "radio_connected"));
    rrc->TraceConnectWithoutContext("HandoverStart", MakeBoundCallback(&HandoverStart, &trace, id));
    rrc->TraceConnectWithoutContext(
        "HandoverEndOk",
        MakeBoundCallback(&RadioEvent, &trace, id, "handover_complete"));
    rrc->TraceConnectWithoutContext("HandoverEndError",
                                    MakeBoundCallback(&RadioEvent, &trace, id, "handover_failed"));
    rrc->TraceConnectWithoutContext(
        "RadioLinkFailure",
        MakeBoundCallback(&RadioEvent, &trace, id, "radio_link_failure"));
}

/**
 * Release the context at the serving cell when the station is ready.
 * @tparam Station Station-side net device type.
 * @tparam Device Cellular vehicle net device type.
 * @tparam GetSapProvider Accessor for the station RRC SAP.
 * @param stations Installed cellular stations.
 * @param device Departing vehicle device.
 * @param getSapProvider Accessor for the station RRC SAP.
 * @return True if cleanup can proceed.
 */
template <class Station, class Device, class GetSapProvider>
bool
ReleaseCellContext(const NetDeviceContainer& stations,
                   Ptr<Device> device,
                   GetSapProvider getSapProvider)
{
    const auto rnti = device->GetRrc()->GetRnti();
    const auto cell = device->GetRrc()->GetCellId();
    for (auto netDevice = stations.Begin(); netDevice != stations.End(); ++netDevice)
    {
        auto station = (*netDevice)->GetObject<Station>();
        if (station->GetCellId() != cell || !station->GetRrc()->HasUeManager(rnti))
        {
            continue;
        }
        auto rrc = station->GetRrc();
        auto manager = rrc->GetUeManager(rnti);
        if (manager->GetImsi() != device->GetImsi())
        {
            continue;
        }
        const auto state = manager->GetState();
        using State = decltype(manager->GetState());
        if (state == State::HANDOVER_PREPARATION || state == State::HANDOVER_JOINING ||
            state == State::HANDOVER_PATH_SWITCH || state == State::HANDOVER_LEAVING)
        {
            return false;
        }
        // A permanent trace exit must also stop scheduling queued data for this UE.
        std::invoke(getSapProvider, *rrc)->RecvIdealUeContextRemoveRequest(rnti);
        break;
    }
    return true;
}

/**
 * Stop service at a permanent trace exit, deferring while an RRC procedure finishes.
 * @tparam Station Station-side net device type.
 * @tparam Device Cellular network device type.
 * @tparam Rrc Vehicle-side RRC type.
 * @tparam GetSapProvider Accessor for the station RRC SAP.
 * @param stations Installed cellular stations.
 * @param device Departing vehicle device.
 * @param channel Channel tracking the vehicle receiver.
 * @param receiver Receiver to remove after radio release.
 * @param stop Simulation stop time.
 * @param getSapProvider Accessor for the station RRC SAP.
 */
template <class Station, class Rrc, class Device, class GetSapProvider>
void
ReleaseVehicle(NetDeviceContainer stations,
               Ptr<Device> device,
               Ptr<SpectrumChannel> channel,
               Ptr<SpectrumPhy> receiver,
               Time stop,
               GetSapProvider getSapProvider)
{
    const auto state = device->GetRrc()->GetState();
    switch (state)
    {
    case Rrc::IDLE_WAIT_SIB2:
    case Rrc::IDLE_RANDOM_ACCESS:
    case Rrc::IDLE_CONNECTING:
    case Rrc::CONNECTED_HANDOVER:
    case Rrc::CONNECTED_REESTABLISHING:
        break;
    default:
        if (ReleaseCellContext<Station>(stations, device, getSapProvider))
        {
            device->GetNas()->Disconnect();
            channel->RemoveRx(receiver);
            return;
        }
        break;
    }
    if (Simulator::Now() + MilliSeconds(50) < stop)
    {
        Simulator::Schedule(MilliSeconds(50),
                            &ReleaseVehicle<Station, Rrc, Device, GetSapProvider>,
                            stations,
                            device,
                            channel,
                            receiver,
                            stop,
                            getSapProvider);
    }
}

/**
 * Record LTE downlink radio measurements in dBm and dB.
 * @param trace Event sink.
 * @param id Stable vehicle ID.
 * @param cell Serving cell ID.
 * @param rnti Radio identifier in the cell.
 * @param rsrp Reference signal power in watts.
 * @param sinr Linear downlink SINR.
 * @param carrier Component carrier index.
 */
void
LteMeasurement(const FlTrace* trace,
               uint32_t id,
               uint16_t cell,
               uint16_t rnti,
               double rsrp,
               double sinr,
               uint8_t carrier)
{
    if (cell && rsrp > 0 && sinr > 0)
    {
        (*trace)({{"event", "lte_measurement"},
                  {"vehicle", id},
                  {"cell", cell},
                  {"rnti", rnti},
                  {"carrier", carrier},
                  {"rsrp_dbm", 10 * std::log10(rsrp) + 30},
                  {"sinr_db", 10 * std::log10(sinr)}});
    }
}

/**
 * Apply the same transport infrastructure to both radio profiles.
 * @param epc Core helper.
 * @param config Resolved backhaul parameters.
 */
void
SetCoreLinks(Ptr<Object> epc, const FlJson& config)
{
    epc->SetAttribute("S1uLinkDataRate", DataRateValue(DataRate("1Gbps")));
    epc->SetAttribute("S1uLinkDelay",
                      TimeValue(NanoSeconds(std::llround(config.at("s1_ms").get<double>() * 1e6))));
    epc->SetAttribute("S1uLinkMtu", UintegerValue(2000));
    epc->SetAttribute("X2LinkDataRate", DataRateValue(DataRate("1Gbps")));
    epc->SetAttribute("X2LinkDelay",
                      TimeValue(NanoSeconds(std::llround(config.at("x2_ms").get<double>() * 1e6))));
    epc->SetAttribute("X2LinkMtu", UintegerValue(2000));
}

/**
 * Install the LTE cellular profile.
 * @param config Resolved radio and backhaul parameters.
 * @param stations Base station nodes.
 * @param vehicles UE nodes.
 * @param ids Stable vehicle IDs in node order.
 * @param stop Simulation stop time.
 * @param trace Event sink.
 * @return IP endpoints and vehicle lifecycle operations.
 */
FlAccess
InstallLte(const FlJson& config,
           const NodeContainer& stations,
           const NodeContainer& vehicles,
           const std::vector<uint32_t>& ids,
           Time stop,
           const FlTrace& trace)
{
    Config::SetDefault("ns3::LteEnbPhy::TxPower",
                       DoubleValue(config.at("station_power_dbm").get<double>()));
    Config::SetDefault("ns3::LteUePhy::TxPower",
                       DoubleValue(config.at("vehicle_power_dbm").get<double>()));
    Config::SetDefault("ns3::LteUePhy::RsrpSinrSamplePeriod", UintegerValue(1000));
    Config::SetDefault("ns3::LteEnbRrc::EpsBearerToRlcMapping",
                       EnumValue(LteEnbRrc::RLC_AM_ALWAYS));
    Config::SetDefault("ns3::LteEnbRrc::SrsPeriodicity", UintegerValue(80));
    Config::SetDefault("ns3::LteEnbRrc::ConnectionSetupTimeoutDuration", TimeValue(Seconds(2)));
    Config::SetDefault("ns3::LteUeRrc::T300", TimeValue(MilliSeconds(400)));
    Config::SetDefault("ns3::LteRlcAm::MaxTxBufferSize", UintegerValue(256 * 1024));
    auto lte = CreateObject<LteHelper>();
    auto epc = CreateObject<PointToPointEpcHelper>();
    SetCoreLinks(epc, config);
    lte->SetEpcHelper(epc);
    lte->SetAttribute("UseIdealRrc", BooleanValue(false));
    lte->SetSchedulerType("ns3::PfFfMacScheduler");
    lte->SetHandoverAlgorithmType("ns3::A3RsrpHandoverAlgorithm");
    lte->SetHandoverAlgorithmAttribute("Hysteresis", DoubleValue(3));
    lte->SetHandoverAlgorithmAttribute("TimeToTrigger", TimeValue(MilliSeconds(160)));
    lte->SetEnbDeviceAttribute("DlEarfcn", UintegerValue(300));
    lte->SetEnbDeviceAttribute("UlEarfcn", UintegerValue(18300));
    lte->SetEnbDeviceAttribute("DlBandwidth", UintegerValue(100));
    lte->SetEnbDeviceAttribute("UlBandwidth", UintegerValue(100));
    lte->SetUeDeviceAttribute("DlEarfcn", UintegerValue(300));
    lte->SetPathlossModelType(ThreeGppUmiStreetCanyonPropagationLossModel::GetTypeId());
    Ptr<ChannelConditionModel> condition;
    if (config.at("line_of_sight").get<bool>())
    {
        condition = CreateObject<AlwaysLosChannelConditionModel>();
    }
    else
    {
        auto umi = CreateObject<ThreeGppUmiStreetCanyonChannelConditionModel>();
        umi->SetAttribute("InterUeSpatialConsistency",
                          BooleanValue(config.value("inter_ue_spatial_consistency", false)));
        umi->SetAttribute("UpdatePeriod", TimeValue(Seconds(1)));
        condition = umi;
    }
    condition->AssignStreams(1300);
    lte->SetPathlossModelAttribute("ChannelConditionModel", PointerValue(condition));
    lte->SetPathlossModelAttribute("ShadowingEnabled",
                                   BooleanValue(config.at("shadowing").get<bool>()));
    if (config.value("lte_eva", true))
    {
        lte->SetAttribute("FadingModel", StringValue("ns3::TraceFadingLossModel"));
        lte->SetFadingModelAttribute("TraceFilename", StringValue(config.at("lte_fading_trace")));
        lte->SetFadingModelAttribute("TraceLength", TimeValue(Seconds(10)));
        lte->SetFadingModelAttribute("SamplesNum", UintegerValue(10000));
        lte->SetFadingModelAttribute("WindowSize", TimeValue(MilliSeconds(500)));
        lte->SetFadingModelAttribute("RbNum", UintegerValue(100));
    }

    auto enbs = lte->InstallEnbDevice(stations);
    auto ues = lte->InstallUeDevice(vehicles);
    auto interfaces = epc->AssignUeIpv4Address(ues);
    lte->AddX2Interface(stations);
    lte->AssignStreams(enbs, 10000);
    lte->AssignStreams(ues, 20000, false);
    for (uint32_t index = 0; index < ids.size(); ++index)
    {
        auto ue = ues.Get(index)->GetObject<LteUeNetDevice>();
        ConnectRrcTraces(ue->GetRrc(), ids[index], trace);
        ue->GetPhy()->TraceConnectWithoutContext(
            "ReportCurrentCellRsrpSinr",
            MakeBoundCallback(&LteMeasurement, &trace, ids[index]));
    }
    return {
        epc->GetPgwNode(),
        epc->GetUeDefaultGatewayAddress(),
        ues,
        interfaces,
        [lte, ues](uint32_t index) { lte->Attach(ues.Get(index)); },
        [enbs, ues, stop](uint32_t index) {
            auto device = ues.Get(index)->GetObject<LteUeNetDevice>();
            auto receiver = device->GetPhy()->GetDlSpectrumPhy();
            ReleaseVehicle<LteEnbNetDevice, LteUeRrc>(enbs,
                                                      device,
                                                      receiver->GetChannel(),
                                                      receiver,
                                                      stop,
                                                      &LteEnbRrc::GetLteEnbRrcSapProvider);
        },
    };
}

#ifdef NS3_VEHICULAR_FL_NR
/**
 * Associate a single-stream UE using the received reference power of each site.
 * @param nr NR helper.
 * @param ue Arriving UE device.
 * @param cells Candidate gNB devices.
 */
void
AttachScalarNr(Ptr<NrHelper> nr, Ptr<NetDevice> ue, const NetDeviceContainer& cells)
{
    auto uePhy = NrHelper::GetUePhy(ue, 0)->GetSpectrumPhy();
    auto loss = uePhy->GetSpectrumChannel()->GetPropagationLossModel();
    auto receiver = ue->GetNode()->GetObject<MobilityModel>();
    Ptr<NetDevice> bestCell;
    double bestPower = -std::numeric_limits<double>::infinity();
    for (auto cell = cells.Begin(); cell != cells.End(); ++cell)
    {
        auto transmitter = (*cell)->GetNode()->GetObject<MobilityModel>();
        const auto power =
            loss->CalcRxPower(NrHelper::GetGnbPhy(*cell, 0)->GetTxPower(), transmitter, receiver);
        if (power > bestPower)
        {
            bestPower = power;
            bestCell = *cell;
        }
    }
    nr->AttachToGnb(ue, bestCell);
}

/**
 * Record serving cell NR measurements as emitted by the UE PHY.
 * @param trace Event sink.
 * @param id Stable vehicle ID.
 * @param rnti Radio identifier in the serving cell.
 * @param cell Measured cell ID.
 * @param rsrpDbm Reference signal power in dBm.
 * @param rsrqDb Reference signal quality in dB.
 * @param serving Whether the measurement refers to the serving cell.
 * @param carrier Component carrier index.
 */
void
NrMeasurement(const FlTrace* trace,
              uint32_t id,
              uint16_t rnti,
              uint16_t cell,
              double rsrpDbm,
              double rsrqDb,
              bool serving,
              uint8_t carrier)
{
    if (serving && cell && std::isfinite(rsrpDbm))
    {
        (*trace)({{"event", "nr_measurement"},
                  {"vehicle", id},
                  {"cell", cell},
                  {"rnti", rnti},
                  {"carrier", carrier},
                  {"rsrp_dbm", rsrpDbm},
                  {"rsrq_db", rsrqDb}});
    }
}

/**
 * Install the NR cellular profile.
 * @param config Resolved radio and backhaul parameters.
 * @param stations Base station nodes.
 * @param vehicles UE nodes.
 * @param ids Stable vehicle IDs in node order.
 * @param stop Simulation stop time.
 * @param trace Event sink.
 * @return IP endpoints and vehicle lifecycle operations.
 */
FlAccess
InstallNr(const FlJson& config,
          const NodeContainer& stations,
          const NodeContainer& vehicles,
          const std::vector<uint32_t>& ids,
          Time stop,
          const FlTrace& trace)
{
    Config::SetDefault("ns3::NrGnbRrc::QosFlowToRlcMapping", EnumValue(NrGnbRrc::RLC_AM_ALWAYS));
    Config::SetDefault("ns3::NrRlcAm::MaxTxBufferSize", UintegerValue(256 * 1024));
    Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod", TimeValue(MilliSeconds(20)));
    auto nr = CreateObject<NrHelper>();
    auto epc = CreateObject<NrPointToPointEpcHelper>();
    const bool los = config.at("line_of_sight").get<bool>();
    const std::string channelModel = config.value("nr_channel", std::string("ThreeGpp"));
    const bool scalarChannel = channelModel == "TwoRay";
    if (!los)
    {
        Config::SetDefault("ns3::NrGnbRrc::HandoverMinTimeOfStay", TimeValue(Seconds(3)));
        Config::SetDefault("ns3::NrGnbRrc::HandoverJoiningTimeoutDuration", TimeValue(Seconds(1)));
        Config::SetDefault("ns3::NrGnbRrc::RntiReservationDuration", TimeValue(Seconds(2)));
        Config::SetDefault("ns3::NrGnbRrc::ConnectionSetupTimeoutDuration", TimeValue(Seconds(2)));
    }
    Ptr<BeamformingHelperBase> beamforming;
    if (los || scalarChannel)
    {
        auto direct = CreateObject<IdealBeamformingHelper>();
        direct->SetBeamformingMethod(DirectPathBeamforming::GetTypeId());
        Config::SetDefault("ns3::ThreeGppChannelModel::LosRayOnly", BooleanValue(true));
        beamforming = direct;
    }
    else
    {
        auto srs = CreateObject<RealisticBeamformingHelper>();
        srs->SetBeamformingMethod(RealisticBeamformingAlgorithm::GetTypeId());
        nr->SetGnbBeamManagerTypeId(RealisticBfManager::GetTypeId());
        beamforming = srs;
    }
    nr->SetBeamformingHelper(beamforming);
    SetCoreLinks(epc, config);
    nr->SetEpcHelper(epc);
    nr->SetAttribute("UseIdealRrc", BooleanValue(false));
    nr->SetSchedulerTypeId(NrMacSchedulerOfdmaPF::GetTypeId());
    if (scalarChannel)
    {
        nr->SetSchedulerAttribute("EnableSrsInUlSlots", BooleanValue(false));
        nr->SetSchedulerAttribute("EnableSrsInFSlots", BooleanValue(false));
    }
    nr->SetHandoverAlgorithmType("ns3::NrA3RsrpHandoverAlgorithm");
    nr->SetHandoverAlgorithmAttribute("Hysteresis", DoubleValue(3));
    nr->SetHandoverAlgorithmAttribute("TimeToTrigger", TimeValue(MilliSeconds(160)));
    nr->SetGnbPhyAttribute("Numerology", UintegerValue(1));
    nr->SetGnbPhyAttribute("Pattern", StringValue(config.at("nr_pattern")));
    nr->SetGnbPhyAttribute("TxPower", DoubleValue(config.at("station_power_dbm").get<double>()));
    nr->SetUePhyAttribute("TxPower", DoubleValue(config.at("vehicle_power_dbm").get<double>()));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(scalarChannel ? 2 : 4));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(scalarChannel ? 2 : 4));
    nr->SetUeAntennaAttribute("NumRows", UintegerValue(scalarChannel ? 1 : 2));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(2));
    auto channel = CreateObject<NrChannelHelper>();
    channel->ConfigureFactories("UMi", los ? "LOS" : "Default", channelModel);
    channel->SetPathlossAttribute("ShadowingEnabled",
                                  BooleanValue(config.at("shadowing").get<bool>()));
    if (!los)
    {
        channel->SetChannelConditionModelAttribute(
            "InterUeSpatialConsistency",
            BooleanValue(config.value("inter_ue_spatial_consistency", false)));
        channel->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(Seconds(1)));
    }
    CcBwpCreator creator;
    CcBwpCreator::SimpleOperationBandConf bandConfig(3.5e9,
                                                     config.at("nr_bandwidth_mhz").get<double>() *
                                                         1e6,
                                                     1);
    auto band = creator.CreateOperationBandContiguousCc(bandConfig);
    channel->AssignChannelsToBands({band});
    auto bwps = CcBwpCreator::GetAllBwps({band});
    auto gnbs = nr->InstallGnbDevice(stations, bwps);
    auto ues = nr->InstallUeDevice(vehicles, bwps);
    auto interfaces = epc->AssignUeIpv4Address(ues);
    nr->AddX2Interface(stations);
    NrHelper::StreamAssignmentParams streams;
    streams.assignEpc = true;
    streams.gnbDevs = gnbs;
    streams.ueDevs = ues;
    streams.beamformingHelper = beamforming;
    streams.gnbDevStream = 10000;
    streams.ueDevStream = 20000;
    nr->AssignStreams(streams);
    // The attachment helper schedules work using iterators into the supplied container.
    auto singleUes = std::make_shared<std::vector<NetDeviceContainer>>();
    singleUes->reserve(ids.size());
    for (uint32_t index = 0; index < ids.size(); ++index)
    {
        singleUes->emplace_back(ues.Get(index));
        auto ue = ues.Get(index)->GetObject<NrUeNetDevice>();
        ConnectRrcTraces(ue->GetRrc(), ids[index], trace);
        ue->GetPhy(0)->TraceConnectWithoutContext(
            "ReportUeMeasurements",
            MakeBoundCallback(&NrMeasurement, &trace, ids[index]));
    }
    return {
        epc->GetPgwNode(),
        epc->GetUeDefaultGatewayAddress(),
        ues,
        interfaces,
        [nr, gnbs, singleUes, scalarChannel](uint32_t index) {
            if (scalarChannel)
            {
                AttachScalarNr(nr, singleUes->at(index).Get(0), gnbs);
            }
            else
            {
                nr->AttachToMaxRsrpGnb(singleUes->at(index), gnbs);
            }
        },
        [gnbs, ues, stop](uint32_t index) {
            auto device = ues.Get(index)->GetObject<NrUeNetDevice>();
            auto receiver = device->GetPhy(0)->GetSpectrumPhy();
            ReleaseVehicle<NrGnbNetDevice, NrUeRrc>(gnbs,
                                                    device,
                                                    receiver->GetSpectrumChannel(),
                                                    receiver,
                                                    stop,
                                                    &NrGnbRrc::GetNrGnbRrcSapProvider);
        },
    };
}
#endif

} // namespace

FlAccess
InstallFlAccess(const std::string& rat,
                const FlJson& config,
                const NodeContainer& stations,
                const NodeContainer& vehicles,
                const std::vector<uint32_t>& ids,
                Time stop,
                const FlTrace& trace)
{
    if (rat == "lte")
    {
        return InstallLte(config, stations, vehicles, ids, stop, trace);
    }
    if (rat == "nr")
    {
#ifdef NS3_VEHICULAR_FL_NR
        return InstallNr(config, stations, vehicles, ids, stop, trace);
#else
        throw std::runtime_error("The NR profile requires 5G-LENA v5.2 in contrib/nr");
#endif
    }
    throw std::invalid_argument("Unsupported radio access technology");
}

} // namespace ns3
