import { FormEvent, useState } from "react";

// Empty in development (the Vite proxy handles it). For a deployed API, set
// VITE_API_URL=https://your-api-url in a .env file before building.
const API_URL: string = import.meta.env.VITE_API_URL ?? "";

interface AskResponse {
  answer: string;
  pages: number[];
  attempts: number;
  latency_ms: number;
}

interface Turn {
  question: string;
  result?: AskResponse;
  error?: string;
}

const EXAMPLES = [
  "Is windscreen damage covered?",
  "What should I do after an accident?",
  "Can I cancel my policy?",
];

export default function App() {
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(false);

  async function ask(text: string) {
    const q = text.trim();
    if (q.length < 3 || loading) return;

    setLoading(true);
    setQuestion("");
    // Add the question first so it shows immediately
    setTurns((prev) => [...prev, { question: q }]);

    let turn: Turn;
    try {
      const res = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      if (!res.ok) {
        throw new Error(
          res.status === 422
            ? "Please enter a longer question (3 to 500 characters)."
            : `The service returned an error (${res.status}).`,
        );
      }
      turn = { question: q, result: (await res.json()) as AskResponse };
    } catch (err) {
      turn = {
        question: q,
        error:
          err instanceof Error
            ? err.message
            : "Could not reach the service. Is the API running?",
      };
    }

    // Replace the pending turn with the finished one
    setTurns((prev) => [...prev.slice(0, -1), turn]);
    setLoading(false);
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  return (
    <main className="app">
      <header>
        <h1>Policy Q&amp;A Assistant</h1>
        <p>
          Ask about the motor policy. Answers come only from the policy
          document and cite page numbers. A claims handler makes the final
          decision.
        </p>
      </header>

      <section className="thread" aria-live="polite">
        {turns.length === 0 && (
          <div className="examples">
            <span>Try:</span>
            {EXAMPLES.map((ex) => (
              <button key={ex} type="button" onClick={() => void ask(ex)}>
                {ex}
              </button>
            ))}
          </div>
        )}

        {turns.map((t, i) => (
          <article key={i} className="turn">
            <div className="q">{t.question}</div>
            {t.result && (
              <div className="a">
                <p>{t.result.answer}</p>
                <footer>
                  Pages retrieved: {t.result.pages.join(", ") || "none"} ·{" "}
                  {t.result.attempts} attempt
                  {t.result.attempts === 1 ? "" : "s"} · {t.result.latency_ms}{" "}
                  ms
                </footer>
              </div>
            )}
            {t.error && <div className="a error">{t.error}</div>}
            {!t.result && !t.error && <div className="a pending">Thinking…</div>}
          </article>
        ))}
      </section>

      <form onSubmit={onSubmit}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about the policy"
          maxLength={500}
          aria-label="Your question"
        />
        <button type="submit" disabled={loading || question.trim().length < 3}>
          {loading ? "Asking…" : "Ask"}
        </button>
      </form>
    </main>
  );
}
