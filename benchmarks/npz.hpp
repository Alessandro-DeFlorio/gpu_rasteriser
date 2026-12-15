// Minimal reader of one array of an .npz file (a zip archive of .npy files, stored or deflated, as
// numpy.savez and numpy.savez_compressed write them), for the samseg meshes the launcher benchmark
// times. Little-endian hosts only. Anything it does not understand throws std::runtime_error.
#pragma once

#include <zlib.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace bench {

template <class V>
struct NpyArray {
  std::vector<V> data;  // C order
  std::vector<int64_t> shape;
};

namespace npz_detail {

using Bytes = std::vector<unsigned char>;
using View = std::span<const unsigned char>;

// The numpy dtype string of the element types the benchmark reads.
template <class V>
inline constexpr const char* descr = nullptr;
template <>
inline constexpr const char* descr<float> = "<f4";
template <>
inline constexpr const char* descr<int32_t> = "<i4";

// Zip format constants (PKWARE APPNOTE 6.3, §4.3).
inline constexpr uint32_t end_of_central_directory_signature = 0x06054b50;
inline constexpr uint32_t central_entry_signature = 0x02014b50;
inline constexpr uint32_t local_header_signature = 0x04034b50;
inline constexpr uint32_t zip64_marker = 0xffffffff;
inline constexpr std::size_t end_of_central_directory_size = 22;
inline constexpr std::size_t central_entry_size = 46;
inline constexpr std::size_t local_header_size = 30;
inline constexpr uint16_t method_stored = 0;
inline constexpr uint16_t method_deflated = 8;

[[noreturn]] inline void fail(const std::filesystem::path& file, const std::string& what) {
  throw std::runtime_error(file.string() + ": " + what);
}

// Check before forming a pointer or adding sizes supplied by the file.
inline View slice(const std::filesystem::path& file, View bytes, std::size_t at, std::size_t size) {
  if (at > bytes.size() || size > bytes.size() - at) {
    fail(file, "offset or size outside the archive entry");
  }
  return bytes.subspan(at, size);
}

// Fixed fields of a header already bounded by slice().
template <class U>
U read_le(View bytes, std::size_t offset) {
  U value;
  std::memcpy(&value, bytes.data() + offset, sizeof(U));
  return value;
}

inline Bytes read_file(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    fail(file, "cannot be opened");
  }
  return Bytes(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline Bytes inflate_raw(const std::filesystem::path& file, const unsigned char* data,
                         std::size_t compressed_size, std::size_t size) {
  // Grow only as the stream produces data. A corrupted size must not allocate gigabytes up front.
  if (compressed_size == 0 || size == 0) {
    fail(file, "empty deflated .npy entry");
  }
  Bytes out(std::min(compressed_size, size));
  z_stream stream{};
  stream.next_in = const_cast<unsigned char*>(data);
  stream.avail_in = static_cast<uInt>(compressed_size);
  // Negative window bits select a raw deflate stream, as stored by zip.
  if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
    fail(file, "zlib could not start");
  }
  int status;
  while (true) {
    stream.next_out = out.data() + stream.total_out;
    stream.avail_out = static_cast<uInt>(out.size() - stream.total_out);
    status = inflate(&stream, Z_FINISH);
    if (status != Z_BUF_ERROR || stream.avail_out != 0 || out.size() == size) {
      break;
    }
    out.resize(std::min(size, out.size() * 2));
  }
  inflateEnd(&stream);
  if (status != Z_STREAM_END || stream.total_out != size || stream.total_in != compressed_size) {
    fail(file, "a deflated entry is damaged");
  }
  return out;
}

// Offsets and sizes come from the 32-bit central directory. Never use a ZIP64 sentinel as a
// byte count or an address.
inline std::size_t zip32(const std::filesystem::path& file, View header, std::size_t offset) {
  const auto value = read_le<uint32_t>(header, offset);
  if (value == zip64_marker) {
    fail(file, "ZIP64 sizes and offsets are unsupported");
  }
  return value;
}

inline Bytes unpack(const std::filesystem::path& file, View archive, View entry, View name) {
  const auto method = read_le<uint16_t>(entry, 10);
  const auto compressed = zip32(file, entry, 20);
  const auto size = zip32(file, entry, 24);
  const auto offset = zip32(file, entry, 42);
  const View local = slice(file, archive, offset, local_header_size);
  if (read_le<uint32_t>(local, 0) != local_header_signature ||
      read_le<uint16_t>(local, 8) != method || read_le<uint16_t>(local, 26) != name.size()) {
    fail(file, "invalid local header");
  }
  const auto local_name = slice(file, archive, offset + local.size(), name.size());
  if (std::memcmp(local_name.data(), name.data(), name.size()) != 0) {
    fail(file, "local filename differs from directory");
  }
  const auto extra_at = offset + local.size() + name.size();
  const View extra = slice(file, archive, extra_at, read_le<uint16_t>(local, 28));
  // numpy.savez reserves two local size slots even for small files. Accept these placeholders
  // only with the matching pair of sizes in the local extra field (tag 1, 16 bytes).
  const auto local_compressed = read_le<uint32_t>(local, 18);
  const auto local_size = read_le<uint32_t>(local, 22);
  if (local_compressed == zip64_marker && local_size == zip64_marker) {
    if (extra.size() < 20 || read_le<uint16_t>(extra, 0) != 1 ||
        read_le<uint16_t>(extra, 2) != 16 || read_le<uint64_t>(extra, 4) != size ||
        read_le<uint64_t>(extra, 12) != compressed) {
      fail(file, "invalid ZIP64 local sizes");
    }
  } else if (local_size != size || local_compressed != compressed) {
    fail(file, "local sizes differ from directory");
  }
  const View data = slice(file, archive, extra_at + extra.size(), compressed);
  if (method == method_stored && compressed == size) {
    return Bytes(data.begin(), data.end());
  }
  if (method == method_deflated) {
    return inflate_raw(file, data.data(), compressed, size);
  }
  fail(file, "invalid stored size or unsupported compression method");
}

// The uncompressed bytes of the archive entry named by 'entry'.
inline Bytes read_entry(const std::filesystem::path& file, const std::string& entry) {
  const Bytes zip = read_file(file);
  if (zip.size() < end_of_central_directory_size) {
    fail(file, "is not a zip archive");
  }
  std::size_t end = zip.size() - end_of_central_directory_size;
  while (read_le<uint32_t>(zip, end) != end_of_central_directory_signature) {
    if (end == 0) {
      fail(file, "is not a zip archive");
    }
    --end;
  }
  const auto footer = View(zip).subspan(end);
  const auto entries = read_le<uint16_t>(footer, 10);
  if (entries == UINT16_MAX ||
      footer.size() - end_of_central_directory_size != read_le<uint16_t>(footer, 20)) {
    fail(file, "unsupported ZIP64 or damaged archive footer");
  }
  const auto start = zip32(file, footer, 16);
  View directory = slice(file, View(zip).first(end), start, zip32(file, footer, 12));
  if (directory.size() != end - start || entries != read_le<uint16_t>(footer, 8)) {
    fail(file, "unsupported or damaged central directory");
  }
  for (uint16_t e = 0; e < entries; ++e) {
    const View header = slice(file, directory, 0, central_entry_size);
    if (read_le<uint32_t>(header, 0) != central_entry_signature) {
      fail(file, "has a damaged central directory");
    }
    const auto name_size = read_le<uint16_t>(header, 28);
    const auto extra_size = read_le<uint16_t>(header, 30);
    const auto comment_size = read_le<uint16_t>(header, 32);
    const View fields =
        slice(file, directory, header.size(), name_size + extra_size + comment_size);
    const View name = fields.first(name_size);
    if (entry.size() == name_size && std::memcmp(name.data(), entry.data(), name_size) == 0) {
      return unpack(file, View(zip).first(start), header, name);
    }
    directory = directory.subspan(header.size() + fields.size());
  }
  fail(file, "has no entry " + entry);
}

// The text between `key` and `end` in the .npy header dictionary.
inline std::string header_value(const std::filesystem::path& file, const std::string& header,
                                const std::string& key, char end) {
  const std::size_t start = header.find(key);
  const std::size_t stop =
      start == std::string::npos ? start : header.find(end, start + key.size());
  if (stop == std::string::npos) {
    fail(file, "has an .npy header without " + key);
  }
  return header.substr(start + key.size(), stop - start - key.size());
}

}  // namespace npz_detail

// Array `name` of the .npz file, which must hold elements of type V (float32 or int32) in C order.
template <class V>
NpyArray<V> read_npz_array(const std::filesystem::path& file, const std::string& name) {
  using namespace npz_detail;
  const Bytes npy = read_entry(file, name + ".npy");
  // .npy format 1.0 has a 2-byte header length at offset 8; 2.0 and 3.0 a 4-byte one.
  const View prefix = slice(file, npy, 0, 10);
  if (std::memcmp(prefix.data(), "\x93NUMPY", 6) != 0 || prefix[6] < 1 || prefix[6] > 3) {
    fail(file, "invalid .npy header");
  }
  const bool version_1 = prefix[6] == 1;
  const std::size_t header_at = version_1 ? 10 : 12;
  const std::size_t header_size =
      version_1 ? read_le<uint16_t>(prefix, 8) : read_le<uint32_t>(slice(file, npy, 0, 12), 8);
  const View text = slice(file, npy, header_at, header_size);
  const std::string header(text.begin(), text.end());
  if (header_value(file, header, "'descr': '", '\'') != descr<V> ||
      header.find("'fortran_order': False") == std::string::npos) {
    fail(file, name + " is not a C-order array of dtype " + descr<V>);
  }

  NpyArray<V> array;
  std::size_t count = 1;
  const View payload = View(npy).subspan(header_at + header_size);
  const std::string extents = header_value(file, header, "'shape': (", ')');
  for (auto at = extents.find_first_not_of(" ,"); at != std::string::npos;) {
    int64_t extent;
    const auto end = extents.data() + extents.size();
    const auto [next, error] = std::from_chars(extents.data() + at, end, extent);
    if (error != std::errc{} || extent < 0 || (next != end && *next != ',') ||
        (extent != 0 && count > SIZE_MAX / static_cast<std::size_t>(extent))) {
      fail(file, name + " has an invalid shape");
    }
    array.shape.push_back(extent);
    count *= static_cast<std::size_t>(extent);
    at = extents.find_first_not_of(" ,", next - extents.data());
  }
  if (payload.size() % sizeof(V) != 0 || count != payload.size() / sizeof(V)) {
    fail(file, name + " has a size that does not match its shape");
  }
  array.data.resize(count);
  if (count != 0) {
    std::memcpy(array.data.data(), payload.data(), payload.size());
  }
  return array;
}

}  // namespace bench
