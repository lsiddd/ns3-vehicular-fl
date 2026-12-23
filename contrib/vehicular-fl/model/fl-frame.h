// SPDX-License-Identifier: GPL-2.0-only
#ifndef NS3_FL_FRAME_H
#define NS3_FL_FRAME_H

#include "nlohmann/json.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace ns3
{

using FlBytes = std::vector<uint8_t>; //!< Model and update content.
using FlJson = nlohmann::json;        //!< FL protocol metadata and experiment events.

constexpr uint32_t FL_PROTOCOL_VERSION = 1;               //!< Current framing version.
constexpr uint32_t FL_MAX_HEADER_BYTES = 16 * 1024;       //!< Maximum JSON header length.
constexpr uint32_t FL_MAX_MODEL_BYTES = 64 * 1024 * 1024; //!< Maximum model content length.

/**
 * @ingroup vehicular-fl
 * A decoded message. The JSON header precedes the binary payload on the stream.
 */
struct FlFrame
{
    FlJson header;   //!< Version, message type and message-specific fields.
    FlBytes payload; //!< Model content, empty for control messages.
};

/**
 * Encode a four-byte big-endian length followed by a UTF-8 JSON header.
 *
 * @param header Message metadata.
 * @param payloadSize Number of bytes that will follow the header.
 * @return Serialized length and header.
 */
FlBytes EncodeFlHeader(FlJson header, uint32_t payloadSize);

/**
 * Read a required unsigned 32-bit field without accepting negative or fractional values.
 *
 * @param header Message metadata.
 * @param name Field name.
 * @return Validated value.
 */
uint32_t FlUint(const FlJson& header, const char* name);

/**
 * @ingroup vehicular-fl
 * Incrementally parse length-prefixed messages across arbitrarily segmented reads.
 */
class FlFrameDecoder
{
  public:
    /**
     * @param maxPayload Largest acceptable message body in bytes.
     */
    explicit FlFrameDecoder(uint32_t maxPayload);

    /**
     * Consume stream bytes and return all newly completed messages.
     *
     * @param bytes Incoming byte range.
     * @return Complete messages in stream order.
     * @throws std::invalid_argument On malformed framing.
     */
    std::vector<FlFrame> Feed(std::span<const uint8_t> bytes);

  private:
    const uint32_t m_maxPayload; //!< Maximum body size.
    uint32_t m_headerSize{0};    //!< Decoded JSON header size, excluding its prefix.
    uint32_t m_bodySize{0};      //!< Declared body size of the current message.
    FlBytes m_header;            //!< Length prefix and buffered JSON bytes.
    FlFrame m_frame;             //!< Message under construction.
};

} // namespace ns3

#endif
