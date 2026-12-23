// SPDX-License-Identifier: GPL-2.0-only
#include "fl-tcp-stream.h"

#include "ns3/packet.h"
#include "ns3/tcp-socket-base.h"

#include <algorithm>
#include <stdexcept>

namespace ns3
{

FlTcpStream::FlTcpStream(Ptr<Socket> socket,
                         uint32_t maxPayload,
                         Receive receive,
                         Closed closed,
                         Traffic traffic)
    : m_socket(socket),
      m_decoder(maxPayload),
      m_receive(std::move(receive)),
      m_closed(std::move(closed)),
      m_traffic(std::move(traffic))
{
    socket->SetRecvCallback(MakeCallback(&FlTcpStream::Read, this));
    socket->SetSendCallback(MakeCallback(&FlTcpStream::Writable, this));
    socket->SetCloseCallbacks(MakeCallback(&FlTcpStream::RemoteClose, this),
                              MakeCallback(&FlTcpStream::RemoteError, this));
    socket->TraceConnectWithoutContext("Retransmission",
                                       MakeCallback(&FlTcpStream::Retransmit, this));
}

FlTcpStream::~FlTcpStream()
{
    Close();
}

void
FlTcpStream::Send(FlJson header, std::shared_ptr<const FlBytes> payload)
{
    if (m_socket)
    {
        if (payload && payload->size() > FL_MAX_MODEL_BYTES)
        {
            throw std::invalid_argument("FL payload exceeds the protocol limit");
        }
        m_queue.push_back(
            {EncodeFlHeader(std::move(header), payload ? payload->size() : 0), std::move(payload)});
        Flush();
    }
}

void
FlTcpStream::Close()
{
    if (!m_socket)
    {
        return;
    }
    Ptr<Socket> socket = std::exchange(m_socket, nullptr);
    socket->SetRecvCallback({});
    socket->SetSendCallback({});
    socket->SetCloseCallbacks({}, {});
    socket->SetConnectCallback({}, {});
    socket->TraceDisconnectWithoutContext("Retransmission",
                                          MakeCallback(&FlTcpStream::Retransmit, this));
    m_queue.clear();
    socket->Close();
}

void
FlTcpStream::Read(Ptr<Socket> socket)
{
    Ptr<FlTcpStream> keepAlive(this);
    while (m_socket)
    {
        auto packet = socket->Recv(64 * 1024, 0);
        if (!packet || packet->GetSize() == 0)
        {
            break;
        }
        FlBytes bytes(packet->GetSize());
        packet->CopyData(bytes.data(), bytes.size());
        m_traffic("stream_rx", bytes.size());
        std::vector<FlFrame> frames;
        try
        {
            frames = m_decoder.Feed(bytes);
        }
        catch (const std::invalid_argument&)
        {
            Fail("invalid_frame");
            return;
        }
        for (auto& frame : frames)
        {
            if (!m_socket)
            {
                return;
            }
            m_receive(std::move(frame));
        }
    }
}

void
FlTcpStream::Writable(Ptr<Socket>, uint32_t)
{
    Flush();
}

void
FlTcpStream::Flush()
{
    Ptr<FlTcpStream> keepAlive(this);
    while (m_socket && !m_queue.empty())
    {
        auto& frame = m_queue.front();
        const size_t headerSize = frame.header.size();
        const auto remaining = frame.offset < headerSize
                                   ? std::span(frame.header).subspan(frame.offset)
                                   : std::span(*frame.payload).subspan(frame.offset - headerSize);
        const auto count =
            std::min<size_t>({remaining.size(), m_socket->GetTxAvailable(), 16 * 1024});
        if (count == 0)
        {
            break;
        }
        const int written = m_socket->Send(Create<Packet>(remaining.data(), count));
        if (written <= 0)
        {
            if (m_socket->GetErrno() != Socket::ERROR_AGAIN &&
                m_socket->GetErrno() != Socket::ERROR_MSGSIZE)
            {
                Fail("socket_write_error");
            }
            break;
        }
        m_traffic("tcp_queued", written);
        frame.offset += written;
        if (frame.offset == headerSize + (frame.payload ? frame.payload->size() : 0))
        {
            m_queue.pop_front();
        }
    }
}

void
FlTcpStream::RemoteClose(Ptr<Socket>)
{
    Fail("peer_closed");
}

void
FlTcpStream::RemoteError(Ptr<Socket>)
{
    Fail("socket_error");
}

void
FlTcpStream::Fail(std::string_view reason)
{
    Ptr<FlTcpStream> keepAlive(this);
    Close();
    m_closed(reason);
}

void
FlTcpStream::Retransmit(Ptr<const Packet> packet,
                        const TcpHeader&,
                        const Address&,
                        const Address&,
                        Ptr<const TcpSocketBase>)
{
    m_traffic("tcp_retransmit", packet->GetSize());
}

} // namespace ns3
