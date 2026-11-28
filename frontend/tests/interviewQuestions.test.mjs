import assert from "node:assert/strict";
import test from "node:test";

import { generateAndRefreshQuestions } from "../lib/interviewQuestions.ts";
import { QUESTION_COUNTS, parseGenerationRunId, parseInterviewQuestions } from "../lib/schemas.ts";

function savedQuestion(position) {
  return {
    id: 130 + position,
    session_id: 17,
    position,
    question_text: `Interview question ${position}?`,
    difficulty: "Easy",
    category: "Technical fundamentals",
    related_skill: null,
    project_reference: null,
    source_type: "ROLE",
    supporting_sources: [{
      source_id: "J0",
      source_type: "ROLE",
      file_name: "Selected interview configuration",
      book_name: null,
      resume_id: null,
      page_start: null,
      page_end: null,
    }],
    relevance_explanation: "Tests a role-specific concept.",
    generation_metadata: { question_basis: "role", topic_id: `role:${position}` },
    created_at: "2026-11-26T05:09:46.488681",
  };
}

test("successful generation ignores a different POST body and displays all saved GET questions", async () => {
  let postCalls = 0;
  let getCalls = 0;
  const savedResponse = {
    session_id: 17,
    generated: true,
    questions: Array.from({ length: 5 }, (_, index) => savedQuestion(index + 1)),
  };

  const response = await generateAndRefreshQuestions(
    async () => {
      postCalls += 1;
      // The POST may acknowledge generation without matching the GET schema.
      return { status: "complete", saved_count: 5 };
    },
    async () => {
      getCalls += 1;
      return savedResponse;
    },
    parseInterviewQuestions,
  );

  assert.equal(postCalls, 1);
  assert.equal(getCalls, 1);
  assert.equal(response.generated, true);
  assert.equal(response.questions.length, 5);
  assert.deepEqual(response.questions.map((question) => question.position), [1, 2, 3, 4, 5]);
});

test("saved questions accept the backend's explicit null run_id", () => {
  const parsed = parseInterviewQuestions({
    session_id: 17,
    generated: true,
    questions: [],
    run_id: null,
  });
  assert.equal(parsed.run_id, null);
});

test("generation response accepts persisted hex run ID only when the header matches", () => {
  const runId = "8eee900876c94c1ea5f005a09c58f262";
  assert.equal(parseGenerationRunId({ run_id: runId }, runId), runId);
  assert.throws(() => parseGenerationRunId({}, runId), /did not include a valid run ID/);
  assert.throws(() => parseGenerationRunId({ run_id: "not-a-run-id" }, "not-a-run-id"), /did not include a valid run ID/);
  assert.throws(() => parseGenerationRunId({ run_id: runId }, "different-id"), /does not match its header/);
});

test("question response rejects malformed non-null run IDs", () => {
  assert.throws(() => parseInterviewQuestions({
    session_id: 17,
    generated: true,
    questions: [],
    run_id: "malformed",
  }), /invalid generation run ID/);
});

test("question count options include 5, 10, 12, and 20 without truncating saved results", async () => {
  assert.ok([5, 10, 12, 20].every((count) => QUESTION_COUNTS.includes(count)));
  for (const count of [10, 12, 20]) {
    const response = await generateAndRefreshQuestions(
      async () => ({ run_id: "8eee900876c94c1ea5f005a09c58f262" }),
      async () => ({
        session_id: 17,
        generated: true,
        questions: Array.from({ length: count }, (_, index) => savedQuestion(index + 1)),
        run_id: null,
      }),
      parseInterviewQuestions,
    );
    assert.equal(response.questions.length, count);
    assert.equal(response.questions.at(-1)?.position, count);
  }
});
