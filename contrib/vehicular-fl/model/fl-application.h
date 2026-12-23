// SPDX-License-Identifier: GPL-2.0-only
#ifndef NS3_FL_APPLICATION_H
#define NS3_FL_APPLICATION_H

#include "fl-tcp-stream.h"

#include "ns3/application.h"
#include "ns3/event-id.h"
#include "ns3/ipv4-address.h"
#include "ns3/nstime.h"

#include <functional>
#include <map>
#include <set>

namespace ns3
{

/**
 * @defgroup vehicular-fl Vehicular federated learning
 * Packet-level simulation of training rounds over cellular networks.
 */

/** Timing and identity of one local training partition. */
struct FlTrainingJob
{
    uint32_t samples; //!< Number of unique examples in the partition.
    Time duration;    //!< Simulated compute time for one local training job.
};

/** Shared run parameters, loaded before either FL application starts. */
struct FlSettings
{
    /**
     * @param round One-based round identifier.
     * @return Scheduled beginning of the round.
     */
    Time Open(uint32_t round) const;

    /**
     * @param round One-based round identifier.
     * @param instant Completion time of a job or delivery.
     * @return True only for completions strictly before the deadline.
     */
    bool BeforeDeadline(uint32_t round, Time instant) const;

    Time start;                             //!< Beginning of the first registration window.
    Time period;                            //!< Interval between round starts.
    Time checkIn;                           //!< Duration of the registration window.
    Time deadline;                          //!< Update deadline relative to the round start.
    uint32_t rounds;                        //!< Number of attempted rounds.
    uint32_t target;                        //!< Maximum number of selected vehicles per round.
    uint32_t quorum;                        //!< Minimum number of accepted updates to aggregate.
    uint32_t modelBytes;                    //!< Serialized size of a full model.
    std::string schema;                     //!< SHA-256 digest of the model tensor layout.
    std::map<uint32_t, FlTrainingJob> jobs; //!< Local jobs keyed by stable vehicle ID.
};

/** Model and cohort selected for a round by a training backend. */
struct FlAssignment
{
    std::vector<uint32_t> vehicles;       //!< Selected vehicle IDs.
    std::shared_ptr<const FlBytes> model; //!< Serialized global parameters.
};

/**
 * @ingroup vehicular-fl
 * Training operations invoked at specific virtual times.
 */
class FlBackend
{
  public:
    virtual ~FlBackend() = default;

    using TrainingResult =
        std::function<FlBytes()>; ///< Collect a local result at compute completion.

    /**
     * @param round One-based round identifier.
     * @param ready Vehicles that registered over the simulated network.
     * @param target Maximum cohort size.
     * @return Selected cohort and current global parameters.
     */
    virtual FlAssignment Assign(uint32_t round,
                                const std::vector<uint32_t>& ready,
                                uint32_t target) = 0;

    /**
     * Prepare a job after a complete download. The default defers Train until collection.
     * The vehicle may leave before collection, in which case Finish releases pending jobs.
     * @param round One-based round identifier.
     * @param vehicle Vehicle performing the job.
     * @param model Global parameters delivered to this vehicle.
     * @return Function called once if the vehicle reaches simulated compute completion.
     */
    virtual TrainingResult PrepareTraining(uint32_t round, uint32_t vehicle, FlBytes model);

    /**
     * @param round One-based round identifier.
     * @param vehicle Vehicle performing the job.
     * @param model Exactly the global parameters delivered to this vehicle.
     * @return Trained local parameters.
     */
    virtual FlBytes Train(uint32_t round, uint32_t vehicle, const FlBytes& model) = 0;

    /**
     * Validate and retain a complete update received by the server.
     *
     * @param round One-based round identifier.
     * @param vehicle Vehicle that submitted the update.
     * @param samples Number of examples used for training.
     * @param update Exactly the parameters delivered to the server.
     * @return Whether the update is valid.
     */
    virtual bool Accept(uint32_t round,
                        uint32_t vehicle,
                        uint32_t samples,
                        const FlBytes& update) = 0;

    /**
     * Finalize the round and release its training state.
     *
     * @param round One-based round identifier.
     * @param aggregate Whether the server reached its quorum.
     * @return Evaluation metrics and the resulting model version.
     */
    virtual FlJson Finish(uint32_t round, bool aggregate) = 0;
};

using FlTrace = std::function<void(FlJson)>; //!< Structured simulation event sink.

/** Byte counters for a single TCP endpoint. */
struct FlTraffic
{
    /**
     * @param event Stream event name.
     * @param bytes Number of bytes associated with the event.
     */
    void Count(std::string_view event, uint32_t bytes);
    /**
     * @return Counters as a JSON object.
     */
    FlJson ToJson() const;

    uint64_t received{0};        //!< Application bytes read from TCP.
    uint64_t queued{0};          //!< Application bytes accepted by TCP.
    uint64_t retransmitted{0};   //!< Retransmitted TCP payload bytes.
    uint64_t retransmissions{0}; //!< TCP retransmission events.
};

/**
 * @ingroup vehicular-fl
 * TCP server for synchronous FL rounds.
 */
class FlServer : public Application
{
  public:
    /**
     * @return Object TypeId.
     */
    static TypeId GetTypeId();

    /**
     * @param port TCP listening port.
     * @param settings Round parameters and known vehicle partitions.
     * @param backend Training backend that outlives the application.
     * @param trace Event sink.
     */
    void Configure(uint16_t port, const FlSettings& settings, FlBackend& backend, FlTrace trace);

  private:
    /** State owned by a single accepted TCP connection. */
    struct Session
    {
        Ptr<FlTcpStream> stream; //!< Frame reader and writer.
        uint32_t vehicle{0};     //!< Registered vehicle ID, zero before check-in.
        FlTraffic traffic;       //!< Byte counts at the server endpoint.
    };

    void StartApplication() override;
    void StopApplication() override;
    void DoDispose() override;
    /** @param round One-based round identifier. */
    void OpenRound(uint32_t round);
    /** Select the cohort at the end of the check-in window. */
    void Select();
    /** Finalize the round at the update deadline. */
    void Finish();
    /**
     * @param socket Accepted TCP socket.
     * @param peer Peer address.
     */
    void AcceptSocket(Ptr<Socket> socket, const Address& peer);
    /**
     * @param id Session identifier.
     * @param frame Message received from this peer.
     */
    void ReceiveFrame(uint64_t id, FlFrame frame);
    /**
     * @param id Session identifier.
     * @param reason Reason the session ended.
     */
    void EndSession(uint64_t id, std::string_view reason);
    /** @param reason Reason the remaining sessions ended. */
    void EndSessions(std::string_view reason);

    uint16_t m_port{0};                        //!< TCP listening port.
    const FlSettings* m_settings{nullptr};     //!< Immutable run settings.
    FlBackend* m_backend{nullptr};             //!< External training backend.
    FlTrace m_trace;                           //!< Run event sink.
    Ptr<Socket> m_listener;                    //!< Listening TCP socket.
    std::map<uint64_t, Session> m_sessions;    //!< Open sessions.
    std::map<uint32_t, uint64_t> m_registered; //!< Check-ins by vehicle.
    std::set<uint32_t> m_selected;             //!< Vehicles selected in this round.
    std::set<uint32_t> m_contributed;          //!< Vehicles whose updates were accepted.
    uint64_t m_sessionId{0};                   //!< ID of the last accepted socket.
    uint32_t m_round{0};                       //!< Current round ID, zero between rounds.
    uint32_t m_version{0};                     //!< Current global model version.
    EventId m_openEvent;                       //!< Next round start event.
    EventId m_selectEvent;                     //!< Selection event for the current round.
    EventId m_finishEvent;                     //!< Deadline event for the current round.
};

/**
 * @ingroup vehicular-fl
 * Vehicle-side check-in, model download, local training and upload.
 */
class FlVehicle : public Application
{
  public:
    /**
     * @return Object TypeId.
     */
    static TypeId GetTypeId();

    /**
     * @param vehicle Stable vehicle ID.
     * @param server Edge server's IPv4 address.
     * @param port TCP port.
     * @param settings Round parameters and local training durations.
     * @param backend Training backend that outlives the application.
     * @param trace Event sink.
     */
    void Configure(uint32_t vehicle,
                   Ipv4Address server,
                   uint16_t port,
                   const FlSettings& settings,
                   FlBackend& backend,
                   FlTrace trace);

  private:
    void StartApplication() override;
    void StopApplication() override;
    void DoDispose() override;
    /** @param round Next round ID. */
    void ScheduleRound(uint32_t round);
    /** @param round Round to join. */
    void OpenRound(uint32_t round);
    /** Open a TCP connection within the check-in window. */
    void Connect();
    /** @param socket Connected socket. */
    void Connected(Ptr<Socket> socket);
    /** @param socket Socket whose connection attempt failed. */
    void ConnectionFailed(Ptr<Socket> socket);
    /** @param frame Message received from the server. */
    void ReceiveFrame(FlFrame frame);
    /** Collect the update when the simulated compute interval completes. */
    void CompleteTraining();
    /** @param reason Reason the session ended. */
    void EndSession(std::string_view reason);
    /** @param event Client event with optional event-specific fields. */
    void Emit(FlJson event) const;

    uint32_t m_vehicle{0};                 //!< Stable vehicle ID.
    Ipv4Address m_server;                  //!< Edge server address.
    uint16_t m_port{0};                    //!< Service port.
    const FlSettings* m_settings{nullptr}; //!< Immutable run settings.
    FlBackend* m_backend{nullptr};         //!< External training backend.
    FlTrace m_trace;                       //!< Run event sink.
    uint32_t m_round{0};                   //!< Current round identifier.
    uint32_t m_version{0};                 //!< Version of the downloaded model.
    uint32_t m_attempts{0};                //!< Connection attempts in the check-in window.
    bool m_hasModel{false};                //!< Whether this session received an assignment.
    Ptr<FlTcpStream> m_stream;             //!< Current TCP session.
    FlBackend::TrainingResult m_result;    ///< Pending training result.
    FlTraffic m_traffic;                   //!< Byte counts at the vehicle endpoint.
    EventId m_openEvent;                   //!< Next round start.
    EventId m_retryEvent;                  //!< Bounded check-in retry.
    EventId m_deadlineEvent;               //!< Session deadline.
    EventId m_trainingEvent;               //!< Local training completion.
};

} // namespace ns3

#endif
