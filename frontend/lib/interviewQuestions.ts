/** Generate on the API, then treat the persisted GET response as canonical. */
export async function generateAndRefreshQuestions<T>(
  generateRequest: () => Promise<unknown>,
  fetchSavedQuestions: () => Promise<unknown>,
  parseSavedQuestions: (value: unknown) => T,
): Promise<T> {
  // The generation endpoint's response body is intentionally opaque here.
  // A successful status means generation completed; the GET endpoint is the
  // durable, canonical representation used by the rest of the page.
  await generateRequest();
  return parseSavedQuestions(await fetchSavedQuestions());
}
