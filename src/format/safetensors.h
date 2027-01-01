#pragma once
// Minimal read-only zero-copy safetensors mmap reader.
// Parses only the JSON header fields required to locate tensors.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4 {

struct TensorView {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;  // absolute byte offset in the shard file
    uint64_t data_end = 0;
    const uint8_t* data = nullptr;
    int shard_index = -1;
    int shard_file_offset_mod16 = 0;  // diagnostic: alignment of tensor payload
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool open(const std::string& path, int shard_index, std::string& err);
    const std::vector<TensorView>& tensors() const { return tensors_; }
    const std::string& path() const { return path_; }
    size_t file_size() const { return size_; }
    // Mapping accessors for advisory hints / page-cache prefault.
    int fd() const { return fd_; }
    const void* mapping() const { return map_; }
    size_t mapping_size() const { return size_; }

private:
    std::string path_;
    int fd_ = -1;
    void* map_ = nullptr;
    size_t size_ = 0;
    uint64_t data_base_ = 0;
    std::vector<TensorView> tensors_;
};

class SafetensorsCollection {
public:
    bool open_dir(const std::string& dir, std::string& err);
    const TensorView* find(std::string_view name) const;
    const TensorView& require(std::string_view name, std::string& err, bool& ok) const;
    const std::vector<std::unique_ptr<SafetensorsFile>>& files() const { return files_; }
    size_t tensor_count() const { return map_.size(); }

private:
    std::vector<std::unique_ptr<SafetensorsFile>> files_;
    std::unordered_map<std::string, const TensorView*> map_;
};

}  // namespace q4
