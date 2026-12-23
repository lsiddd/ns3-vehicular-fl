// SPDX-License-Identifier: GPL-2.0-only
#include "fl-ipc-backend.h"

#include <array>
#include <cerrno>
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace ns3
{

FlIpcBackend::FlIpcBackend(const std::string& path, std::chrono::seconds timeout, bool background)
    : m_timeout(timeout),
      m_background(background)
{
    if (timeout <= std::chrono::seconds::zero() || timeout > std::chrono::hours(24))
    {
        throw std::invalid_argument("IPC timeout must be between 1 and 86400 seconds");
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path))
    {
        throw std::runtime_error("Path exceeds the Unix socket address limit");
    }
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    m_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (m_fd < 0)
    {
        throw std::runtime_error("Could not create the training socket");
    }
    if (::connect(m_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0)
    {
        const auto error = errno;
        ::close(m_fd);
        throw std::runtime_error(std::string("Could not reach the training process: ") +
                                 std::strerror(error));
    }
}

FlIpcBackend::~FlIpcBackend()
{
    ::close(m_fd);
}

void
FlIpcBackend::WaitFor(short events, Clock::time_point deadline) const
{
    pollfd socket{m_fd, events, 0};
    while (true)
    {
        const auto remaining =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        if (remaining.count() <= 0)
        {
            throw std::runtime_error("Training IPC timeout on request " +
                                     std::to_string(m_requestId));
        }
        const int ready = ::poll(&socket, 1, static_cast<int>(remaining.count()));
        if (ready > 0)
        {
            return;
        }
        if (ready < 0 && errno != EINTR)
        {
            throw std::runtime_error(std::string("Training socket poll failed: ") +
                                     std::strerror(errno));
        }
    }
}

void
FlIpcBackend::Write(std::span<const uint8_t> bytes, Clock::time_point deadline) const
{
    while (!bytes.empty())
    {
        WaitFor(POLLOUT, deadline);
        const auto count = ::send(m_fd, bytes.data(), bytes.size(), MSG_DONTWAIT);
        if (count < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
        {
            continue;
        }
        if (count <= 0)
        {
            throw std::runtime_error("Connection to the training process closed during a write");
        }
        bytes = bytes.subspan(count);
    }
}

FlFrame
FlIpcBackend::Exchange(FlJson header, std::span<const uint8_t> payload)
{
    try
    {
        header["request_id"] = ++m_requestId;
        const auto deadline = Clock::now() + m_timeout;
        Write(EncodeFlHeader(std::move(header), payload.size()), deadline);
        Write(payload, deadline);
        std::array<uint8_t, 64 * 1024> buffer;
        while (true)
        {
            WaitFor(POLLIN, deadline);
            const auto count = ::recv(m_fd, buffer.data(), buffer.size(), MSG_DONTWAIT);
            if (count < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            {
                continue;
            }
            if (count <= 0)
            {
                throw std::runtime_error("The training process closed without replying");
            }
            auto frames = m_decoder.Feed(std::span(buffer).first(count));
            if (frames.empty())
            {
                continue;
            }
            if (frames.size() != 1 || FlUint(frames[0].header, "request_id") != m_requestId)
            {
                throw std::runtime_error("Unexpected reply from the training process");
            }
            if (!frames[0].header.at("ok").get<bool>())
            {
                throw std::runtime_error("Training process: " +
                                         frames[0].header.at("error").get<std::string>());
            }
            return std::move(frames.front());
        }
    }
    catch (const FlJson::exception& error)
    {
        throw std::runtime_error(std::string("Invalid training reply: ") + error.what());
    }
    catch (const std::invalid_argument& error)
    {
        throw std::runtime_error(std::string("Invalid training frame: ") + error.what());
    }
}

FlAssignment
FlIpcBackend::Assign(uint32_t round, const std::vector<uint32_t>& ready, uint32_t target)
{
    auto reply =
        Exchange({{"type", "ASSIGN"}, {"round", round}, {"ready", ready}, {"target", target}});
    return {reply.header.at("vehicles").get<std::vector<uint32_t>>(),
            std::make_shared<const FlBytes>(std::move(reply.payload))};
}

FlBackend::TrainingResult
FlIpcBackend::PrepareTraining(uint32_t round, uint32_t vehicle, FlBytes model)
{
    if (!m_background)
    {
        return FlBackend::PrepareTraining(round, vehicle, std::move(model));
    }
    Exchange({{"type", "SUBMIT"}, {"round", round}, {"vehicle", vehicle}}, model);
    return [this, round, vehicle]() {
        return Exchange({{"type", "COLLECT"}, {"round", round}, {"vehicle", vehicle}}).payload;
    };
}

FlBytes
FlIpcBackend::Train(uint32_t round, uint32_t vehicle, const FlBytes& model)
{
    return Exchange({{"type", "TRAIN"}, {"round", round}, {"vehicle", vehicle}}, model).payload;
}

bool
FlIpcBackend::Accept(uint32_t round, uint32_t vehicle, uint32_t samples, const FlBytes& update)
{
    return Exchange(
               {{"type", "ACCEPT"}, {"round", round}, {"vehicle", vehicle}, {"samples", samples}},
               update)
        .header.at("accepted")
        .get<bool>();
}

FlJson
FlIpcBackend::Finish(uint32_t round, bool aggregate)
{
    auto reply = Exchange({{"type", "FINISH"}, {"round", round}, {"aggregate", aggregate}});
    reply.header.erase("request_id");
    reply.header.erase("protocol");
    reply.header.erase("payload_bytes");
    reply.header.erase("ok");
    return reply.header;
}

} // namespace ns3
