// Blocking bounded queue between pipeline stages. A full queue blocks the producer (back
// pressure) unless push is called with drop_oldest = true, which is what a real-time reader
// wants: stale frames are discarded instead of building latency.
#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

namespace rt3d {

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

  // Returns false if the queue was closed. With drop_oldest the call never blocks.
  bool push(T item, bool drop_oldest = false) {
    std::unique_lock<std::mutex> lock(mu_);
    if (drop_oldest) {
      if (closed_) return false;
      if (q_.size() >= capacity_) {
        q_.pop_front();
        ++dropped_;
      }
    } else {
      not_full_.wait(lock, [&] { return closed_ || q_.size() < capacity_; });
      if (closed_) return false;
    }
    q_.push_back(std::move(item));
    not_empty_.notify_one();
    return true;
  }

  // Blocks until an item is available; nullopt once the queue is closed and drained.
  std::optional<T> pop() {
    std::unique_lock<std::mutex> lock(mu_);
    not_empty_.wait(lock, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return std::nullopt;
    T item = std::move(q_.front());
    q_.pop_front();
    not_full_.notify_one();
    return item;
  }

  void close() {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    not_empty_.notify_all();
    not_full_.notify_all();
  }

  size_t dropped() const {
    std::lock_guard<std::mutex> lock(mu_);
    return dropped_;
  }

 private:
  size_t capacity_;
  mutable std::mutex mu_;
  std::condition_variable not_empty_, not_full_;
  std::deque<T> q_;
  bool closed_ = false;
  size_t dropped_ = 0;
};

}  // namespace rt3d
