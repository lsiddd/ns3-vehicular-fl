// SPDX-License-Identifier: GPL-2.0-only
#ifndef NS3_FL_IPC_BACKEND_H
#define NS3_FL_IPC_BACKEND_H

#include "ns3/fl-application.h"

#include <chrono>

namespace ns3
{

/** Request/response connection to the local Python training process. */
class FlIpcBackend : public FlBackend
{
  public:
    /**
     * @param path Private Unix socket path.
     * @param timeout Wall-clock budget for a complete request and response.
     * @param background Submit local jobs as soon as their downloads complete.
     */
    FlIpcBackend(const std::string& path, std::chrono::seconds timeout, bool background);
    ~FlIpcBackend() override;
    FlIpcBackend(const FlIpcBackend&) = delete;
    FlIpcBackend& operator=(const FlIpcBackend&) = delete;

    FlAssignment Assign(uint32_t round,
                        const std::vector<uint32_t>& ready,
                        uint32_t target) override;
    TrainingResult PrepareTraining(uint32_t round, uint32_t vehicle, FlBytes model) override;
    FlBytes Train(uint32_t round, uint32_t vehicle, const FlBytes& model) override;
    bool Accept(uint32_t round, uint32_t vehicle, uint32_t samples, const FlBytes& update) override;
    FlJson Finish(uint32_t round, bool aggregate) override;

  private:
    using Clock = std::chrono::steady_clock; ///< Host clock independent of simulator time.

    /**
     * @param header Request metadata.
     * @param payload Optional request body.
     * @return Validated worker reply.
     */
    FlFrame Exchange(FlJson header, std::span<const uint8_t> payload = {});
    /**
     * Wait until the socket can make progress or the exchange expires.
     * @param events Poll events for the pending operation.
     * @param deadline Absolute request deadline.
     */
    void WaitFor(short events, Clock::time_point deadline) const;
    /**
     * @param bytes Byte range to write in full.
     * @param deadline Absolute request deadline.
     */
    void Write(std::span<const uint8_t> bytes, Clock::time_point deadline) const;

    std::chrono::seconds m_timeout; ///< Maximum wall time per exchange.
    bool m_background;              ///< Whether Python trains while the simulator advances.
    int m_fd{-1};                   //!< Host operating system socket.
    uint32_t m_requestId{0};        //!< Last request identifier.
    FlFrameDecoder m_decoder{FL_MAX_MODEL_BYTES}; //!< Parser for worker responses.
};

} // namespace ns3

#endif
