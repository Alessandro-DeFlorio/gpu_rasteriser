// Minimal reader of one array of an .npz file (a zip archive of .npy files, stored or deflated, as
// numpy.savez and numpy.savez_compressed write them), for the samseg meshes the launcher benchmark
// times. Little-endian hosts only. Anything it does not understand throws std::runtime_error.
#pragma once

#include <zlib.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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
inline constexpr std::size_t end_of_central_directory_size = 22;
inline constexpr std::size_t central_entry_size = 46;
inline constexpr std::size_t local_header_size = 30;
inline constexpr uint16_t method_stored = 0;
inline constexpr uint16_t method_deflated = 8;

[[noreturn]] inline void fail(const std::filesystem::path& file, const std::string& what) {
  throw std::runtime_error(file.string() + ": " + what);
}

template <class U>
U read_le(const Bytes& bytes, std::size_t offset) {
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
  Bytes out(size);
  z_stream stream{};
  stream.next_in = const_cast<unsigned char*>(data);
  stream.avail_in = static_cast<uInt>(compressed_size);
  stream.next_out = out.data();
  stream.avail_out = static_cast<uInt>(size);
  // Negative window bits: a raw deflate stream, as zip entries hold.
  if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
    fail(file, "zlib could not start");
  }
  const int status = inflate(&stream, Z_FINISH);
  inflateEnd(&stream);
  if (status != Z_STREAM_END || stream.total_out != size) {
    fail(file, "a deflated entry is damaged");
  }
  return out;
}

// The uncompressed bytes of the archive entry `entry`.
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
  const uint16_t entries = read_le<uint16_t>(zip, end + 10);
  std::size_t at = read_le<uint32_t>(zip, end + 16);
  for (uint16_t e = 0; e < entries; ++e) {
    if (read_le<uint32_t>(zip, at) != central_entry_signature) {
      fail(file, "has a damaged central directory");
    }
    const uint16_t method = read_le<uint16_t>(zip, at + 10);
    const std::size_t compressed_size = read_le<uint32_t>(zip, at + 20);
    const std::size_t size = read_le<uint32_t>(zip, at + 24);
    const std::size_t name_size = read_le<uint16_t>(zip, at + 28);
    const std::size_t extra_size = read_le<uint16_t>(zip, at + 30);
    const std::size_t comment_size = read_le<uint16_t>(zip, at + 32);
    const std::size_t local = read_le<uint32_t>(zip, at + 42);
    const std::string name(reinterpret_cast<const char*>(zip.data() + at + central_entry_size),
                           name_size);
    if (name == entry) {
      const unsigned char* data = zip.data() + local + local_header_size +
                                  read_le<uint16_t>(zip, local + 26) +
                                  read_le<uint16_t>(zip, local + 28);
      if (method == method_stored) {
        return Bytes(data, data + size);
      }
      if (method == method_deflated) {
        return inflate_raw(file, data, compressed_size, size);
      }
      fail(file, "entry " + entry + " uses an unsupported compression method");
    }
    at += central_entry_size + name_size + extra_size + comment_size;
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
  const bool version_1 = npy.at(6) == 1;
  const std::size_t header_at = version_1 ? 10 : 12;
  const std::size_t header_size =
      version_1 ? read_le<uint16_t>(npy, 8) : std::size_t{read_le<uint32_t>(npy, 8)};
  const std::string header(reinterpret_cast<const char*>(npy.data() + header_at), header_size);
  if (header_value(file, header, "'descr': '", '\'') != descr<V> ||
      header.find("'fortran_order': False") == std::string::npos) {
    fail(file, name + " is not a C-order array of dtype " + descr<V>);
  }

  NpyArray<V> array;
  std::size_t count = 1;
  std::string extents = header_value(file, header, "'shape': (", ')');
  for (std::size_t at = 0; at < extents.size();) {
    std::size_t used = 0;
    array.shape.push_back(std::stoll(extents.substr(at), &used));
    count *= static_cast<std::size_t>(array.shape.back());
    at = extents.find_first_of("0123456789", at + used);
  }
  if (npy.size() != header_at + header_size + count * sizeof(V)) {
    fail(file, name + " has a size that does not match its shape");
  }
  array.data.resize(count);
  std::memcpy(array.data.data(), npy.data() + header_at + header_size, count * sizeof(V));
  return array;
}

}  // namespace bench
