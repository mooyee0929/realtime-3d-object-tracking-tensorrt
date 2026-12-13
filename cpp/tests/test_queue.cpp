#include <catch2/catch_test_macros.hpp>
#include <thread>

#include "rt3d/bounded_queue.hpp"

using rt3d::BoundedQueue;

TEST_CASE("queue: producer/consumer preserves order with back pressure") {
  BoundedQueue<int> q(2);
  std::vector<int> got;
  std::thread consumer([&] {
    while (auto v = q.pop()) got.push_back(*v);
  });
  for (int i = 0; i < 1000; ++i) REQUIRE(q.push(i));
  q.close();
  consumer.join();
  REQUIRE(got.size() == 1000);
  for (int i = 0; i < 1000; ++i) REQUIRE(got[i] == i);
  REQUIRE(q.dropped() == 0);
}

TEST_CASE("queue: drop_oldest never blocks and keeps the newest items") {
  BoundedQueue<int> q(3);
  for (int i = 0; i < 10; ++i) REQUIRE(q.push(i, true));
  REQUIRE(q.dropped() == 7);
  q.close();
  REQUIRE(*q.pop() == 7);
  REQUIRE(*q.pop() == 8);
  REQUIRE(*q.pop() == 9);
  REQUIRE_FALSE(q.pop());
  REQUIRE_FALSE(q.push(1));
}
