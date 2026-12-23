// SPDX-License-Identifier: GPL-2.0-only
#ifndef NS3_FL_TCP_STREAM_H
#define NS3_FL_TCP_STREAM_H

#include "fl-frame.h"

#include "ns3/simple-ref-count.h"
#include "ns3/socket.h"

#include <deque>
#include <functional>
#include <memory>
#include <string_view>

namespace ns3
{

class TcpHeader;
class TcpSocketBase;

/**
 * @ingroup vehicular-fl
 * Framed FL messages over an ns-3 TCP byte stream.
 */
class FlTcpStream : public SimpleRefCount<FlTcpStream>
{
  public:
    using Receive = std::function<void(FlFrame)>;         //!< Complete-frame callback.
    using Closed = std::function<void(std::string_view)>; //!< Connection termination callback.
    using Traffic = std::function<void(std::string_view, uint32_t)>; //!< Byte accounting callback.

    /**
     * @param socket Connected or connecting TCP socket.
     * @param maxPayload Maximum message body size.
     * @param receive Complete-frame callback.
     * @param closed Connection termination callback.
     * @param traffic Byte accounting callback for stream reads and TCP retransmissions.
     */
    FlTcpStream(Ptr<Socket> socket,
                uint32_t maxPayload,
                Receive receive,
                Closed closed,
                Traffic traffic);
    ~FlTcpStream();

    /**
     * Queue a frame and write as much as the TCP buffer will accept.
     *
     * @param header Message metadata.
     * @param payload Optional shared model data.
     */
    void Send(FlJson header, std::shared_ptr<const FlBytes> payload = {});

    /** Release the socket and any unsent application data. */
    void Close();

  private:
    /** A frame queued for transmission. */
    struct Pending
    {
        FlBytes header;                         //!< Serialized header with its length.
        std::shared_ptr<const FlBytes> payload; //!< Immutable message body.
        size_t offset{0};                       //!< Bytes already accepted by TCP.
    };

    /** @param socket Readable TCP socket. */
    void Read(Ptr<Socket> socket);
    /**
     * @param socket Writable TCP socket.
     * @param space Available bytes reported by TCP.
     */
    void Writable(Ptr<Socket> socket, uint32_t space);
    /** @param socket TCP socket receiving a close notification. */
    void RemoteClose(Ptr<Socket> socket);
    /** @param socket TCP socket receiving a failure notification. */
    void RemoteError(Ptr<Socket> socket);
    /** @param reason Termination reason. */
    void Fail(std::string_view reason);
    /** Continue the queued writes. */
    void Flush();
    /**
     * @param packet Retransmitted TCP payload.
     * @param header TCP header.
     * @param local Local endpoint.
     * @param remote Remote endpoint.
     * @param socket Retransmitting socket.
     */
    void Retransmit(Ptr<const Packet> packet,
                    const TcpHeader& header,
                    const Address& local,
                    const Address& remote,
                    Ptr<const TcpSocketBase> socket);

    Ptr<Socket> m_socket;        //!< Underlying TCP socket.
    FlFrameDecoder m_decoder;    //!< Stream framing state.
    Receive m_receive;           //!< Complete-frame callback.
    Closed m_closed;             //!< Connection termination callback.
    Traffic m_traffic;           //!< Stream and retransmission counters.
    std::deque<Pending> m_queue; //!< Application data awaiting TCP writes.
};

} // namespace ns3

#endif
