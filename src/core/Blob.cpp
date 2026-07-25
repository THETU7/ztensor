// ztensor/core/Blob.cpp

#include "ztensor/zt/Blob.h"

#include "core/MemoryManager.h"

namespace zt {

Blob::Blob(std::size_t byte_size, const Device& device) : device_(device) {
    data_ptr_ = MemoryManager::Malloc(byte_size, device);
    // No deleter: MemoryManager::Free is used on destruction.
}

Blob::Blob(const Device& device,
           void* data_ptr,
           std::function<void(void*)> deleter)
    : data_ptr_(data_ptr), device_(device), deleter_(std::move(deleter)) {}

Blob::~Blob() {
    if (deleter_) {
        deleter_(data_ptr_);
    } else if (data_ptr_ != nullptr) {
        MemoryManager::Free(data_ptr_, device_);
    }
}

}  // namespace zt
