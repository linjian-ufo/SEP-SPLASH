#pragma once
namespace seppia::ada89 {
// The prefill planner is queried during both scratch sizing and execution.
// The mode remains constant throughout a model lifetime.
bool prompt_plan() noexcept;
unsigned* recurrent_count() noexcept;
}
