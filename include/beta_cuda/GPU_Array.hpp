#pragma once

#include <cstddef> // for size_t

enum class MemoryState {
    HOST_ONLY,
    DEVICE_ONLY,
    IN_SYNC   
};

// Array with one copy in pinned CPU memory and one in GPU memory. It tracks which copy is newer and
// copies between them when needed. CUDA errors are thrown as std::runtime_error.
template <typename T>
class GPU_Array { 
public:
    GPU_Array();
    GPU_Array(size_t size);
    GPU_Array(const T *data, size_t size);
    
    // Rule of 5
    ~GPU_Array();
    GPU_Array(const GPU_Array &other); // Copy constructor
    GPU_Array(GPU_Array &&other) noexcept; // Move constructor
    GPU_Array &operator=(const GPU_Array &other); // Copy assignment
    GPU_Array &operator=(GPU_Array &&other) noexcept; // Move assignment



    // get_*: read only. *_data(): for writing, the other copy becomes outdated. Use
    // require_updated=false if everything is going to be overwritten.
    // set_*: replace the first 'size' elements (std::out_of_range if there are not that many).
    const T *get_device_data();
    T *device_data(bool require_updated=true);
    void set_device_data(const T *data, size_t size, bool copy_to_host=true);

    const T *get_host_data();
    T *host_data(bool require_updated=true);
    void set_host_data(const T *data, size_t size, bool copy_to_device=true);

    size_t get_size() const;
    MemoryState get_memory_state() const;

private:
    // allocate() and free() look at the pointers, so they must never be uninitialised
    size_t size = 0;
    T *data_d = nullptr;
    T *data_h = nullptr;
    MemoryState memory_state = MemoryState::IN_SYNC;

private:
    void copy_to_device();
    void copy_to_host();
    void copy_from(const GPU_Array &other);
    void swap(GPU_Array &other) noexcept;
    void allocate(size_t elements);
    void free();

};
