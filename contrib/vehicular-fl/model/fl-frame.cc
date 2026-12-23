// SPDX-License-Identifier: GPL-2.0-only
#include "fl-frame.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ns3
{

uint32_t
FlUint(const FlJson& header, const char* name)
{
    auto field = header.find(name);
    if (field == header.end() || !field->is_number_integer() ||
        (!field->is_number_unsigned() && field->get<int64_t>() < 0) ||
        field->get<uint64_t>() > std::numeric_limits<uint32_t>::max())
    {
        throw std::invalid_argument(std::string("Invalid FL field: ") + name);
    }
    return field->get<uint32_t>();
}

FlBytes
EncodeFlHeader(FlJson header, uint32_t payloadSize)
{
    header["protocol"] = FL_PROTOCOL_VERSION;
    header["payload_bytes"] = payloadSize;
    const std::string json = header.dump();
    if (json.size() > FL_MAX_HEADER_BYTES || payloadSize > FL_MAX_MODEL_BYTES)
    {
        throw std::invalid_argument("FL frame exceeds the protocol limits");
    }
    auto size = static_cast<uint32_t>(json.size());
    FlBytes result{static_cast<uint8_t>(size >> 24),
                   static_cast<uint8_t>(size >> 16),
                   static_cast<uint8_t>(size >> 8),
                   static_cast<uint8_t>(size)};
    result.insert(result.end(), json.begin(), json.end());
    return result;
}

FlFrameDecoder::FlFrameDecoder(uint32_t maxPayload)
    : m_maxPayload(std::min(maxPayload, FL_MAX_MODEL_BYTES))
{
}

std::vector<FlFrame>
FlFrameDecoder::Feed(std::span<const uint8_t> bytes)
{
    std::vector<FlFrame> completed;
    const auto append = [&bytes](FlBytes& dest, size_t target) {
        const auto count = std::min(bytes.size(), target - dest.size());
        const auto chunk = bytes.first(count);
        dest.insert(dest.end(), chunk.begin(), chunk.end());
        bytes = bytes.subspan(count);
        return dest.size() == target;
    };

    while (!bytes.empty())
    {
        if (m_headerSize == 0)
        {
            if (!append(m_header, 4))
            {
                break;
            }
            for (uint8_t octet : m_header)
            {
                m_headerSize = (m_headerSize << 8) | octet;
            }
            if (m_headerSize == 0 || m_headerSize > FL_MAX_HEADER_BYTES)
            {
                throw std::invalid_argument("Invalid FL header length");
            }
        }

        if (m_frame.header.is_null())
        {
            if (!append(m_header, 4 + m_headerSize))
            {
                break;
            }
            m_frame.header = FlJson::parse(m_header.begin() + 4, m_header.end(), nullptr, false);
            if (!m_frame.header.is_object() ||
                FlUint(m_frame.header, "protocol") != FL_PROTOCOL_VERSION)
            {
                throw std::invalid_argument("Invalid FL protocol header");
            }
            m_bodySize = FlUint(m_frame.header, "payload_bytes");
            if (m_bodySize > m_maxPayload)
            {
                throw std::invalid_argument("FL payload exceeds the configured limit");
            }
        }

        if (append(m_frame.payload, m_bodySize))
        {
            completed.push_back(std::move(m_frame));
            m_frame = {};
            m_header.clear();
            m_headerSize = 0;
            m_bodySize = 0;
        }
    }
    return completed;
}

} // namespace ns3
