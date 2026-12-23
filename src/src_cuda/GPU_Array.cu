#include "beta_cuda/GPU_Array.hpp"
#include "cuda_check.hpp"

#include <stdexcept>
#include <utility>

/* --------------- GPU_Array Class  --------------- */

template <typename T>
GPU_Array<T>::GPU_Array() {}

template <typename T>
GPU_Array<T>::GPU_Array(size_t size){
    this->allocate(size);
}

template <typename T>
GPU_Array<T>::GPU_Array(const T *data, size_t size){
    this->allocate(size);
    try {
        this->set_host_data(data, size);
    } catch (...) {
        this->free(); // the destructor does not run if the constructor throws
        throw;
    }
}

// Rule of 5

// I.-   Destructor
template <typename T>
GPU_Array<T>::~GPU_Array(){
    this->free();
}

// II.-  Copy constructor
template <typename T>
GPU_Array<T>::GPU_Array(const GPU_Array &other){
    this->allocate(other.size);
    try {
        this->copy_from(other);
    } catch (...) {
        this->free();
        throw;
    }
}

// III.- Copy assignment. If the copy fails, this array is not modified.
template <typename T>
GPU_Array<T> &GPU_Array<T>::operator=(const GPU_Array &other){
    if (this != &other){
        GPU_Array copy(other);
        this->swap(copy);
    }
    return *this;
}

// IV.-  Move constructor. The moved-from array is left empty.
template <typename T>
GPU_Array<T>::GPU_Array(GPU_Array &&other) noexcept {
    this->swap(other);
}

// V.-   Move assignment. The moved-from array is left empty.
template <typename T>
GPU_Array<T> &GPU_Array<T>::operator=(GPU_Array &&other) noexcept {
    if (this != &other){
        this->free();
        this->swap(other);
    }
    return *this;
}

template <typename T>
const T *GPU_Array<T>::get_device_data(){
    if (this->memory_state == MemoryState::HOST_ONLY)
        this->copy_to_device();

    return this->data_d;
}

template <typename T>
T *GPU_Array<T>::device_data(bool require_updated){
    if (require_updated && this->memory_state == MemoryState::HOST_ONLY)
        this->copy_to_device();

    this->memory_state = MemoryState::DEVICE_ONLY;
    return this->data_d;
}

template <typename T>
void GPU_Array<T>::set_device_data(const T *data, size_t size, bool copy_to_host){
    if (size > this->size)
        throw std::out_of_range("GPU_Array: more data than elements in the array");

    // The elements that are not replaced must be up to date too
    T *destination = this->device_data(size < this->size);
    if (size > 0)
        check(cudaMemcpy(destination, data, size * sizeof(T), cudaMemcpyDeviceToDevice), "copying inside the GPU");

    if (copy_to_host)
        this->copy_to_host();
}

template <typename T>
const T *GPU_Array<T>::get_host_data(){
    if (this->memory_state == MemoryState::DEVICE_ONLY)
        this->copy_to_host();

    return this->data_h;
}

template <typename T>
T *GPU_Array<T>::host_data(bool require_updated){
    if (require_updated && this->memory_state == MemoryState::DEVICE_ONLY)
        this->copy_to_host();

    this->memory_state = MemoryState::HOST_ONLY;
    return this->data_h;
}

template <typename T>
void GPU_Array<T>::set_host_data(const T *data, size_t size, bool copy_to_device){
    if (size > this->size)
        throw std::out_of_range("GPU_Array: more data than elements in the array");

    // The elements that are not replaced must be up to date too
    T *destination = this->host_data(size < this->size);
    if (size > 0)
        check(cudaMemcpy(destination, data, size * sizeof(T), cudaMemcpyHostToHost), "copying in CPU memory");

    if (copy_to_device)
        this->copy_to_device();
}

template <typename T>
size_t GPU_Array<T>::get_size() const {
    return this->size;
}

template <typename T>
MemoryState GPU_Array<T>::get_memory_state() const {
    return this->memory_state;
}

/* --------------- Private Methods  --------------- */

template <typename T>
void GPU_Array<T>::copy_to_device(){
    if (this->size > 0)
        check(cudaMemcpy(this->data_d, this->data_h, this->size * sizeof(T), cudaMemcpyHostToDevice), "copying to the GPU");
    this->memory_state = MemoryState::IN_SYNC;
}

template <typename T>
void GPU_Array<T>::copy_to_host(){
    if (this->size > 0)
        check(cudaMemcpy(this->data_h, this->data_d, this->size * sizeof(T), cudaMemcpyDeviceToHost), "copying from the GPU");
    this->memory_state = MemoryState::IN_SYNC;
}

// Copies the up-to-date data of an array of the same size
template <typename T>
void GPU_Array<T>::copy_from(const GPU_Array &other){
    if (other.size > 0 && other.memory_state != MemoryState::DEVICE_ONLY)
        check(cudaMemcpy(this->data_h, other.data_h, other.size * sizeof(T), cudaMemcpyHostToHost), "copying in CPU memory");
    if (other.size > 0 && other.memory_state != MemoryState::HOST_ONLY)
        check(cudaMemcpy(this->data_d, other.data_d, other.size * sizeof(T), cudaMemcpyDeviceToDevice), "copying inside the GPU");
    this->memory_state = other.memory_state;
}

template <typename T>
void GPU_Array<T>::swap(GPU_Array &other) noexcept {
    std::swap(this->size, other.size);
    std::swap(this->data_d, other.data_d);
    std::swap(this->data_h, other.data_h);
    std::swap(this->memory_state, other.memory_state);
}

template <typename T>
void GPU_Array<T>::free(){
    if (this->data_d != nullptr)
        cudaFree(this->data_d);
    if (this->data_h != nullptr)
        cudaFreeHost(this->data_h);

    this->data_d = nullptr;
    this->data_h = nullptr;
    this->size = 0;
    this->memory_state = MemoryState::IN_SYNC;
}

template <typename T>
void GPU_Array<T>::allocate(size_t elements){
    this->free();
    if (elements == 0)
        return;
    try {
        check(cudaMalloc(&this->data_d, elements * sizeof(T)), "allocating GPU memory");
        check(cudaMallocHost(&this->data_h, elements * sizeof(T)), "allocating pinned memory");
    } catch (...) {
        this->free();
        throw;
    }
    this->size = elements;
}


template class GPU_Array<int>;
template class GPU_Array<float>;
template class GPU_Array<double>;
