// SPDX-License-Identifier: GPL-2.0-only
#include "fl-application.h"

#include "ns3/inet-socket-address.h"
#include "ns3/simulator.h"
#include "ns3/tcp-socket-factory.h"

#include <algorithm>
#include <stdexcept>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(FlServer);
NS_OBJECT_ENSURE_REGISTERED(FlVehicle);

Time
FlSettings::Open(uint32_t round) const
{
    return start + (round - 1) * period;
}

bool
FlSettings::BeforeDeadline(uint32_t round, Time instant) const
{
    return instant < Open(round) + deadline;
}

FlBackend::TrainingResult
FlBackend::PrepareTraining(uint32_t round, uint32_t vehicle, FlBytes model)
{
    return
        [this, round, vehicle, model = std::move(model)]() { return Train(round, vehicle, model); };
}

void
FlTraffic::Count(std::string_view event, uint32_t bytes)
{
    if (event == "stream_rx")
    {
        received += bytes;
    }
    else if (event == "tcp_queued")
    {
        queued += bytes;
    }
    else if (event == "tcp_retransmit")
    {
        retransmitted += bytes;
        ++retransmissions;
    }
}

FlJson
FlTraffic::ToJson() const
{
    return {{"stream_rx_bytes", received},
            {"tcp_queued_bytes", queued},
            {"tcp_retransmit_bytes", retransmitted},
            {"tcp_retransmissions", retransmissions}};
}

TypeId
FlServer::GetTypeId()
{
    static TypeId tid = TypeId("ns3::FlServer")
                            .SetParent<Application>()
                            .SetGroupName("VehicularFl")
                            .AddConstructor<FlServer>();
    return tid;
}

void
FlServer::Configure(uint16_t port, const FlSettings& settings, FlBackend& backend, FlTrace trace)
{
    m_port = port;
    m_settings = &settings;
    m_backend = &backend;
    m_trace = std::move(trace);
}

void
FlServer::StartApplication()
{
    if (!m_settings || !m_backend || !m_trace)
    {
        throw std::logic_error("Configure the FL server before starting it");
    }
    m_listener = Socket::CreateSocket(GetNode(), TcpSocketFactory::GetTypeId());
    if (m_listener->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port)) != 0 ||
        m_listener->Listen() != 0)
    {
        throw std::runtime_error("Could not start FL listener");
    }
    m_listener->SetAcceptCallback({}, MakeCallback(&FlServer::AcceptSocket, this));
    m_openEvent =
        Simulator::Schedule(m_settings->start - Simulator::Now(), &FlServer::OpenRound, this, 1);
}

void
FlServer::StopApplication()
{
    m_openEvent.Cancel();
    m_selectEvent.Cancel();
    m_finishEvent.Cancel();
    EndSessions("server_stop");
    if (m_listener)
    {
        m_listener->SetAcceptCallback({}, {});
        m_listener->Close();
        m_listener = nullptr;
    }
}

void
FlServer::DoDispose()
{
    StopApplication();
    Application::DoDispose();
}

void
FlServer::OpenRound(uint32_t round)
{
    m_round = round;
    m_registered.clear();
    m_selected.clear();
    m_contributed.clear();
    m_trace({{"event", "round_open"}, {"round", round}, {"version", m_version}});
    m_selectEvent = Simulator::Schedule(m_settings->checkIn, &FlServer::Select, this);
    m_finishEvent = Simulator::Schedule(m_settings->deadline, &FlServer::Finish, this);
    if (round < m_settings->rounds)
    {
        m_openEvent =
            Simulator::Schedule(m_settings->period, &FlServer::OpenRound, this, round + 1);
    }
}

void
FlServer::Select()
{
    std::vector<uint32_t> ready;
    for (const auto& [vehicle, id] : m_registered)
    {
        if (m_sessions.contains(id))
        {
            ready.push_back(vehicle);
        }
    }
    auto assignment = m_backend->Assign(m_round, ready, m_settings->target);
    m_selected.insert(assignment.vehicles.begin(), assignment.vehicles.end());
    if (m_selected.size() != assignment.vehicles.size() || m_selected.size() > m_settings->target ||
        !std::includes(ready.begin(), ready.end(), m_selected.begin(), m_selected.end()) ||
        (!m_selected.empty() &&
         (!assignment.model || assignment.model->size() != m_settings->modelBytes)))
    {
        throw std::runtime_error("Training backend returned an invalid assignment");
    }

    m_trace({{"event", "round_selected"},
             {"round", m_round},
             {"ready", ready},
             {"selected", m_selected}});
    for (uint32_t vehicle : ready)
    {
        auto it = m_sessions.find(m_registered.at(vehicle));
        if (it == m_sessions.end())
        {
            continue;
        }
        auto stream = it->second.stream;
        if (m_selected.contains(vehicle))
        {
            m_trace({{"event", "model_sent"},
                     {"round", m_round},
                     {"vehicle", vehicle},
                     {"model_bytes", assignment.model->size()}});
            stream->Send({{"type", "ROUND_MODEL"},
                          {"round", m_round},
                          {"vehicle", vehicle},
                          {"version", m_version},
                          {"schema", m_settings->schema},
                          {"deadline_ns",
                           (m_settings->Open(m_round) + m_settings->deadline).GetNanoSeconds()}},
                         assignment.model);
        }
        else
        {
            stream->Send({{"type", "RESULT"},
                          {"round", m_round},
                          {"vehicle", vehicle},
                          {"version", m_version},
                          {"status", "not_selected"}});
        }
    }
}

void
FlServer::Finish()
{
    const bool aggregate = m_contributed.size() >= m_settings->quorum;
    FlJson result = m_backend->Finish(m_round, aggregate);
    m_version += aggregate;
    if (FlUint(result, "model_version") != m_version)
    {
        throw std::runtime_error("Training backend and server disagree on model version");
    }
    for (uint32_t vehicle : m_selected)
    {
        if (!m_contributed.contains(vehicle))
        {
            m_trace({{"event", "missed_update"}, {"round", m_round}, {"vehicle", vehicle}});
        }
    }
    result.update({{"event", "round_closed"},
                   {"round", m_round},
                   {"status", aggregate ? "aggregated" : "skipped"},
                   {"accepted", m_contributed},
                   {"selected_count", m_selected.size()},
                   {"quorum", m_settings->quorum}});
    m_trace(std::move(result));
    EndSessions("deadline");
    m_round = 0;
}

void
FlServer::AcceptSocket(Ptr<Socket> socket, const Address&)
{
    if (!m_round || Simulator::Now() >= m_settings->Open(m_round) + m_settings->checkIn)
    {
        socket->Close();
        return;
    }
    const auto id = ++m_sessionId;
    auto& session = m_sessions[id];
    session.stream = Create<FlTcpStream>(
        socket,
        m_settings->modelBytes,
        [this, id](FlFrame frame) { ReceiveFrame(id, std::move(frame)); },
        [this, id](std::string_view reason) { EndSession(id, reason); },
        [this, id](std::string_view event, uint32_t bytes) {
            m_sessions.at(id).traffic.Count(event, bytes);
        });
}

void
FlServer::ReceiveFrame(uint64_t id, FlFrame frame)
{
    auto& session = m_sessions.at(id);
    uint32_t vehicle;
    uint32_t version;
    std::string type;
    try
    {
        vehicle = FlUint(frame.header, "vehicle");
        version = FlUint(frame.header, "version");
        type = frame.header.at("type").get<std::string>();
        if (FlUint(frame.header, "round") != m_round || !m_settings->jobs.contains(vehicle))
        {
            EndSession(id, "wrong_round_or_vehicle");
            return;
        }
    }
    catch (const FlJson::exception&)
    {
        EndSession(id, "invalid_header");
        return;
    }
    catch (const std::invalid_argument&)
    {
        EndSession(id, "invalid_header");
        return;
    }

    const auto now = Simulator::Now();
    if (type == "CHECK_IN" && session.vehicle == 0 && frame.payload.empty() && version == 0 &&
        now < m_settings->Open(m_round) + m_settings->checkIn &&
        m_registered.emplace(vehicle, id).second)
    {
        session.vehicle = vehicle;
        m_trace({{"event", "check_in"}, {"round", m_round}, {"vehicle", vehicle}});
        return;
    }
    if (type != "UPDATE" || session.vehicle != vehicle || !m_selected.contains(vehicle))
    {
        EndSession(id, "unexpected_message");
        return;
    }

    const char* status = "invalid_update";
    uint32_t samples = 0;
    try
    {
        samples = FlUint(frame.header, "samples");
    }
    catch (const std::invalid_argument&)
    {
        // A missing sample count invalidates the update.
    }
    if (m_contributed.contains(vehicle))
    {
        status = "duplicate";
    }
    else if (!m_settings->BeforeDeadline(m_round, now))
    {
        status = "late";
    }
    else if (version == m_version && frame.header.contains("schema") &&
             frame.header["schema"] == m_settings->schema &&
             frame.payload.size() == m_settings->modelBytes &&
             samples == m_settings->jobs.at(vehicle).samples &&
             m_backend->Accept(m_round, vehicle, samples, frame.payload))
    {
        m_contributed.insert(vehicle);
        status = "accepted";
    }
    m_trace({{"event", "update_received"},
             {"round", m_round},
             {"vehicle", vehicle},
             {"model_bytes", frame.payload.size()},
             {"samples", samples},
             {"status", status}});
    auto stream = session.stream;
    stream->Send({{"type", "RESULT"},
                  {"round", m_round},
                  {"vehicle", vehicle},
                  {"version", m_version},
                  {"status", status}});
}

void
FlServer::EndSession(uint64_t id, std::string_view reason)
{
    auto session = m_sessions.extract(id);
    if (session.empty())
    {
        return;
    }
    auto& value = session.mapped();
    value.stream->Close();
    auto event = value.traffic.ToJson();
    event.update({{"event", "server_session"},
                  {"round", m_round},
                  {"vehicle", value.vehicle},
                  {"status", reason}});
    m_trace(std::move(event));
}

void
FlServer::EndSessions(std::string_view reason)
{
    while (!m_sessions.empty())
    {
        EndSession(m_sessions.begin()->first, reason);
    }
}

TypeId
FlVehicle::GetTypeId()
{
    static TypeId tid = TypeId("ns3::FlVehicle")
                            .SetParent<Application>()
                            .SetGroupName("VehicularFl")
                            .AddConstructor<FlVehicle>();
    return tid;
}

void
FlVehicle::Configure(uint32_t vehicle,
                     Ipv4Address server,
                     uint16_t port,
                     const FlSettings& settings,
                     FlBackend& backend,
                     FlTrace trace)
{
    m_vehicle = vehicle;
    m_server = server;
    m_port = port;
    m_settings = &settings;
    m_backend = &backend;
    m_trace = std::move(trace);
}

void
FlVehicle::StartApplication()
{
    if (!m_settings || !m_backend || !m_trace)
    {
        throw std::logic_error("Configure the FL vehicle before starting it");
    }
    const auto now = Simulator::Now();
    uint32_t round = 1;
    if (now >= m_settings->start)
    {
        round += (now - m_settings->start).GetNanoSeconds() / m_settings->period.GetNanoSeconds();
        round += now >= m_settings->Open(round) + m_settings->checkIn;
    }
    ScheduleRound(round);
}

void
FlVehicle::StopApplication()
{
    m_openEvent.Cancel();
    EndSession("vehicle_exit");
}

void
FlVehicle::DoDispose()
{
    StopApplication();
    Application::DoDispose();
}

void
FlVehicle::ScheduleRound(uint32_t round)
{
    if (round <= m_settings->rounds)
    {
        const auto offset = MilliSeconds((m_vehicle * 37ULL) % 101);
        const auto start = std::max(Simulator::Now(), m_settings->Open(round) + offset);
        m_openEvent =
            Simulator::Schedule(start - Simulator::Now(), &FlVehicle::OpenRound, this, round);
    }
}

void
FlVehicle::OpenRound(uint32_t round)
{
    EndSession("round_changed");
    m_round = round;
    m_attempts = 0;
    m_hasModel = false;
    ScheduleRound(round + 1);
    const auto deadline = m_settings->Open(round) + m_settings->deadline;
    m_deadlineEvent =
        Simulator::Schedule(deadline - Simulator::Now(), &FlVehicle::EndSession, this, "deadline");
    Connect();
}

void
FlVehicle::Connect()
{
    if (Simulator::Now() >= m_settings->Open(m_round) + m_settings->checkIn)
    {
        Emit({{"event", "check_in_failed"}, {"status", "registration_closed"}});
        return;
    }
    ++m_attempts;
    auto socket = Socket::CreateSocket(GetNode(), TcpSocketFactory::GetTypeId());
    m_traffic = {};
    m_stream = Create<FlTcpStream>(
        socket,
        m_settings->modelBytes,
        [this](FlFrame frame) { ReceiveFrame(std::move(frame)); },
        [this](std::string_view reason) { EndSession(reason); },
        [this](std::string_view event, uint32_t bytes) { m_traffic.Count(event, bytes); });
    socket->SetConnectCallback(MakeCallback(&FlVehicle::Connected, this),
                               MakeCallback(&FlVehicle::ConnectionFailed, this));
    if (socket->Bind() != 0 || socket->Connect(InetSocketAddress(m_server, m_port)) != 0)
    {
        ConnectionFailed(socket);
    }
}

void
FlVehicle::Connected(Ptr<Socket>)
{
    if (Simulator::Now() >= m_settings->Open(m_round) + m_settings->checkIn)
    {
        EndSession("registration_closed");
        return;
    }
    auto stream = m_stream;
    stream->Send(
        {{"type", "CHECK_IN"}, {"round", m_round}, {"vehicle", m_vehicle}, {"version", 0}});
}

void
FlVehicle::ConnectionFailed(Ptr<Socket>)
{
    if (!m_stream)
    {
        return;
    }
    m_stream->Close();
    m_stream = nullptr;
    auto event = m_traffic.ToJson();
    event.update({{"event", "vehicle_session"}, {"status", "connect_failed"}});
    Emit(std::move(event));
    const auto wait = MilliSeconds(100 * (1u << std::min(m_attempts, 3u)));
    if (m_attempts < 4 && Simulator::Now() + wait < m_settings->Open(m_round) + m_settings->checkIn)
    {
        m_retryEvent = Simulator::Schedule(wait, &FlVehicle::Connect, this);
    }
}

void
FlVehicle::ReceiveFrame(FlFrame frame)
{
    const auto deadline = m_settings->Open(m_round) + m_settings->deadline;
    try
    {
        if (FlUint(frame.header, "round") != m_round ||
            FlUint(frame.header, "vehicle") != m_vehicle ||
            !m_settings->BeforeDeadline(m_round, Simulator::Now()))
        {
            EndSession("wrong_round_or_vehicle");
            return;
        }
        const auto type = frame.header.at("type").get<std::string>();
        if (type == "RESULT" && frame.payload.empty())
        {
            const auto status = frame.header.at("status").get<std::string>();
            Emit({{"event", "result_received"}, {"status", status}});
            EndSession(status);
            return;
        }
        if (type != "ROUND_MODEL" || m_hasModel || frame.payload.size() != m_settings->modelBytes ||
            frame.header.at("schema") != m_settings->schema ||
            frame.header.at("deadline_ns") != deadline.GetNanoSeconds())
        {
            EndSession("invalid_message");
            return;
        }
        m_version = FlUint(frame.header, "version");
    }
    catch (const FlJson::exception&)
    {
        EndSession("invalid_message");
        return;
    }
    catch (const std::invalid_argument&)
    {
        EndSession("invalid_message");
        return;
    }

    m_hasModel = true;
    const auto duration = m_settings->jobs.at(m_vehicle).duration;
    Emit({{"event", "model_received"},
          {"version", m_version},
          {"model_bytes", frame.payload.size()},
          {"compute_ns", duration.GetNanoSeconds()}});
    if (m_settings->BeforeDeadline(m_round, Simulator::Now() + duration))
    {
        m_result = m_backend->PrepareTraining(m_round, m_vehicle, std::move(frame.payload));
        m_trainingEvent = Simulator::Schedule(duration, &FlVehicle::CompleteTraining, this);
    }
}

void
FlVehicle::CompleteTraining()
{
    auto update = std::make_shared<const FlBytes>(m_result());
    m_result = {};
    if (update->size() != m_settings->modelBytes)
    {
        throw std::runtime_error("Training backend returned a model of the wrong size");
    }
    const auto samples = m_settings->jobs.at(m_vehicle).samples;
    Emit({{"event", "update_sent"}, {"samples", samples}, {"model_bytes", update->size()}});
    auto stream = m_stream;
    stream->Send({{"type", "UPDATE"},
                  {"round", m_round},
                  {"vehicle", m_vehicle},
                  {"version", m_version},
                  {"schema", m_settings->schema},
                  {"samples", samples}},
                 update);
}

void
FlVehicle::EndSession(std::string_view reason)
{
    m_retryEvent.Cancel();
    m_deadlineEvent.Cancel();
    m_trainingEvent.Cancel();
    m_result = {};
    if (m_stream)
    {
        m_stream->Close();
        m_stream = nullptr;
        auto event = m_traffic.ToJson();
        event.update({{"event", "vehicle_session"}, {"status", reason}});
        Emit(std::move(event));
    }
}

void
FlVehicle::Emit(FlJson event) const
{
    event.update({{"round", m_round}, {"vehicle", m_vehicle}});
    m_trace(std::move(event));
}

} // namespace ns3
