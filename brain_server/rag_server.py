# rag_server.py (Run on Host PC)
import os
import time
from fastapi import FastAPI, UploadFile, File
import whisper
from dotenv import load_dotenv

# Modern LangChain imports (Replacing deprecated syntax)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma


# --- Phase 3b: condense-step fix -----------------------------------------
# Phase 3 (see body_client/benchmark/FINDINGS.md) measured that the
# condensing LLM call was writing a full markdown ANSWER instead of a short
# rewritten question on 120/120 follow-ups (median 1208 chars; a correct
# rewrite is ~50). Three independent changes, each switchable on its own so
# their individual contribution can be measured separately.
CONDENSE_PROMPT_V2 = True   # restructured, few-shot contextualize_prompt
CONDENSE_MAX_TOKENS = True  # separate, capped (max_tokens, temp=0) condense LLM
CONDENSE_GUARD = True       # discard answer-shaped output, fall back to raw question


def invoke_with_retry(chain, payload, max_attempts=3, base_delay=3, stats=None):
    """
    Gemini's free tier occasionally returns a transient 503 'high demand'
    error. This retries with a short increasing delay before giving up,
    so a single busy moment doesn't kill the whole conversation.

    If a `stats` dict is passed, stats["attempts"] is set to the number of
    attempts made (1 = no retry), so retry sleeps show up in the latency data.
    """
    last_error = None
    for attempt in range(1, max_attempts + 1):
        if stats is not None:
            stats["attempts"] = attempt
        try:
            return chain.invoke(payload)
        except Exception as e:
            last_error = e
            err_str = str(e)
            if any(marker in err_str for marker in ("503", "UNAVAILABLE", "500", "INTERNAL")):
                print(f"Busy (attempt {attempt}/{max_attempts}), retrying...")
                time.sleep(base_delay * attempt)
            else:
                raise  # not a transient issue, don't retry
    raise last_error


# Load environment variables (API Keys)
load_dotenv()

app = FastAPI()

print("Loading OpenAI Whisper Speech-to-Text model...")
stt_model = whisper.load_model("base")

print("Connecting to your local Chroma Neurodiversity Vector Database...")
# FIX 1: Match your ingestion engine! Use Gemini Embeddings, not OpenAI
class PlainStrEmbeddings(GoogleGenerativeAIEmbeddings):
    """langchain-core 1.6 hands the history-condensed question over as a
    TextAccessor (a str subclass); the Google embedding API answers that with
    500 INTERNAL every time. Converting to a plain str fixes it."""
    def embed_query(self, text, **kwargs):
        return super().embed_query(str(text), **kwargs)


embeddings = PlainStrEmbeddings(model="models/gemini-embedding-001")
# Force Chroma to read the correct, legacy default collection name
vector_db = Chroma(
    persist_directory="brain_server/neuro_db",
    embedding_function=embeddings,
    collection_name="langchain"
)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})  # Fetch top 3 relevant chunks

# FIX 2: Generation LLM -- Claude (Gemini embeddings above stay unchanged,
# since the existing vector DB was built with them; only generation uses
# Claude).
llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.3)

# --- CONVERSATION MEMORY ---
# In-memory chat history, shared across the session (this is a single
# robot having one conversation at a time, not a multi-user server, so a
# simple global list is enough -- no per-user session tracking needed).
# Capped so a long recording/demo session doesn't balloon token usage
# forever; keeps the last MAX_HISTORY_TURNS exchanges.
chat_history = []
MAX_HISTORY_TURNS = 5

def trim_history():
    """Keeps only the most recent MAX_HISTORY_TURNS exchanges (each
    exchange = 1 human message + 1 AI message = 2 list entries)."""
    max_messages = MAX_HISTORY_TURNS * 2
    if len(chat_history) > max_messages:
        del chat_history[: len(chat_history) - max_messages]


# Step 1 of history-aware RAG: reformulate a follow-up question (e.g.
# "what can a manager do about that?") into a standalone question that
# makes sense WITHOUT the prior conversation, using the chat history --
# this reformulated question is what actually gets used for retrieval.
#
# --- ORIGINAL (pre-fix, phase 3 baseline) -- kept for audit, not used when
# CONDENSE_PROMPT_V2 is True. This is the prompt that produced a full
# markdown answer instead of a short question on 120/120 follow-ups: it
# gives the "don't answer, just reformulate" rule BEFORE the history and
# question, with no length limit and no examples.
# contextualize_prompt = ChatPromptTemplate.from_messages([
#     ("system",
#      "Given a chat history and the latest user question, which might "
#      "reference earlier context (e.g. using words like 'that' or 'it'), "
#      "rewrite it as a standalone question that can be understood without "
#      "the chat history. Do NOT answer the question, just reformulate it "
#      "if needed, otherwise return it unchanged."),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
# Live copy of the exact same original prompt (identical text to the
# commented block above), so CONDENSE_PROMPT_V2 = False actually works as a
# switch instead of just leaving the old code inert.
contextualize_prompt_v1 = ChatPromptTemplate.from_messages([
    ("system",
     "Given a chat history and the latest user question, which might "
     "reference earlier context (e.g. using words like 'that' or 'it'), "
     "rewrite it as a standalone question that can be understood without "
     "the chat history. Do NOT answer the question, just reformulate it "
     "if needed, otherwise return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# --- V2 (phase 3b fix) -- the "respond with ONLY the question" rule is
# repeated and placed AFTER the history and the question itself (recency:
# models attend more reliably to instructions near the end of the prompt
# than to ones stated up front in a system message), with three worked
# examples in the exact shape the real call uses (a prior Q/A turn, then a
# human turn ending in the rule, then the correct short-question reply):
# two context-dependent rewrites ("that" / "in adults") and one case where
# the latest message already stands alone and must be returned unchanged.
_CONDENSE_RULE = (
    "---\n"
    "Respond with ONLY the rewritten standalone question above, and "
    "nothing else: no explanation, no preamble, no markdown formatting, "
    "and do NOT answer it. If the message above already stands alone "
    "without needing the conversation history, repeat it unchanged."
)
contextualize_prompt_v2 = ChatPromptTemplate.from_messages([
    ("system",
     "You rewrite a user's latest message into a short, standalone "
     "question that makes sense without the conversation history."),

    # Example 1: context-dependent follow-up ("that").
    ("human", "What is dyslexia?"),
    ("ai", "Dyslexia is a learning difference that makes it harder to "
           "connect letters to sounds and decode words on a page."),
    ("human", f"How can a teacher help a student with that in class?\n\n{_CONDENSE_RULE}"),
    ("ai", "How can a teacher help a student with dyslexia in class?"),

    # Example 2: context-dependent follow-up ("in adults").
    ("human", "What is ADHD?"),
    ("ai", "ADHD is a neurodevelopmental condition involving differences "
           "in attention, impulse control, and activity regulation."),
    ("human", f"What about in adults?\n\n{_CONDENSE_RULE}"),
    ("ai", "What does ADHD look like in adults?"),

    # Example 3: already standalone -- correct output is unchanged.
    ("human", "What is autism?"),
    ("ai", "Autism is a neurodevelopmental condition that affects how "
           "someone communicates, interacts, and processes sensory "
           "information."),
    ("human", f"What are some common strengths people with ADHD have?\n\n{_CONDENSE_RULE}"),
    ("ai", "What are some common strengths people with ADHD have?"),

    MessagesPlaceholder("chat_history"),
    ("human", "{input}\n\n" + _CONDENSE_RULE),
])

# CHANGE 2: a separate, capped LLM used only for condensing. temperature=0
# because this is a deterministic rewriting task, not creative generation.
# NOTE: the cap alone is NOT a fix -- a truncated essay cut off at 100
# tokens is a FAST but still-wrong retrieval query (e.g. "Here are some
# strengths that are commonly associated with ADHD:  **Creativity**..." cut
# off mid-list). It's a backstop against CHANGE 1 not working, not a
# replacement for getting the model to write a short question in the
# first place.
condense_llm = (
    ChatAnthropic(model="claude-sonnet-4-6", temperature=0, max_tokens=100)
    if CONDENSE_MAX_TOKENS else llm
)

# Built from the same three pieces create_history_aware_retriever would
# have used internally (contextualize_prompt | llm | StrOutputParser()),
# but written out explicitly so condense/retrieve/generate can each be
# timed on their own -- see ask_nao(). Behaviour is unchanged: this is
# only invoked when chat_history is non-empty, exactly like the prebuilt
# version's internal branch.
condense_chain = (
    (contextualize_prompt_v2 if CONDENSE_PROMPT_V2 else contextualize_prompt_v1)
    | condense_llm
    | StrOutputParser()
)


def _looks_like_answer(text):
    """CHANGE 3 guard: a correct rewrite is one short question, not an
    answer. Flags output that looks like the model answered instead of
    just rewriting -- too long, a newline, or markdown bullet/bold markers."""
    if len(text) > 200:
        return True
    if "\n" in text:
        return True
    if "**" in text:
        return True
    if any(line.strip().startswith("-") for line in text.split("\n")):
        return True
    return False

# FIX 3: System prompt -- now also aware of chat history for generation,
# not just retrieval, so NAO's actual answer can reference earlier turns
# naturally (e.g. "as I mentioned...").
system_prompt = (
    "You are NAO, a friendly robot talking OUT LOUD to curious people about "
    "neurodiversity (autism, ADHD, dyslexia, and related topics). This is a "
    "spoken conversation, not a written document, so:\n"
    "- Keep answers SHORT: 2-3 sentences maximum, ever.\n"
    "- Use warm, plain, everyday language -- no citations, no bullet points, "
    "no clinical jargon, no academic tone, even if the source material is "
    "written that way. Translate it into how a friendly person would "
    "actually say it out loud.\n"
    "- Base answers on the context below; if it's missing something, briefly "
    "say so rather than improvising heavily.\n"
    "- When explaining a concept, it often helps to briefly ground it in a "
    "short, relatable everyday scenario (a student in class, someone at "
    "work, a family gathering) before or while explaining it -- but don't "
    "force this onto every answer if it doesn't fit naturally.\n"
    "- ONLY when your answer describes a real challenge, barrier, or "
    "difficulty someone faces, pair it with at least one concrete, "
    "practical thing that helps -- a remedy, not just the problem. Do NOT "
    "add a 'solution' to answers that are simply explaining what "
    "something is (e.g. definitions, lists of conditions) -- that would "
    "feel forced. Only challenges get paired with solutions.\n"
    "- If the person's question refers back to something earlier in the "
    "conversation (e.g. 'what can be done about that'), use the chat "
    "history to understand what they mean.\n"
    "- ALWAYS end your answer with one short, natural follow-up question "
    "inviting the person to keep the conversation going. This applies to "
    "every answer, regardless of whether a solution was also included.\n\n"
    "Context:\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# FIX 4: question_answer_chain takes {input, chat_history, context} and
# returns the answer string directly (default output_parser=StrOutputParser).
# Called explicitly as the GENERATE step in ask_nao(), after condense/retrieve.
question_answer_chain = create_stuff_documents_chain(llm, prompt)

INTRO_TEXT = (
    "Hi there! I'm NAO, and I love talking about how different brains work. "
    "I can tell you about things like autism, ADHD, and dyslexia, and what "
    "makes each brain unique. What would you like to know?"
)

@app.get("/intro")
async def get_intro():
    """
    Returns a fixed, canned introduction -- no RAG/LLM call needed,
    so it's instant and doesn't depend on the vector DB or API key
    being warmed up yet. Call this once at the start of a session.
    Also resets chat history, so a new session starts fresh.
    """
    chat_history.clear()
    return {"answer": INTRO_TEXT}

@app.post("/ask")
async def ask_nao(audio: UploadFile = File(...)):
    # --- LATENCY: durations are measured here, in this process, because
    # perf_counter() values from two different processes can't be subtracted.
    t_start = time.perf_counter()
    timing = {
        # Exchanges already in history BEFORE this question. 0 means the
        # chain skips its history-condensing LLM call, so 0-rows are not
        # comparable with >0-rows.
        "history_turns": len(chat_history) // 2,
        "attempts": 0,  # stays 0 if we never reach the RAG chain
    }

    # 1. Save incoming audio temporarily
    temp_filename = "temp.wav"
    with open(temp_filename, "wb") as f:
        f.write(await audio.read())

    print("Transcribing audio question from NAO...")
    # 2. Convert Speech to Text
    t0 = time.perf_counter()
    result = stt_model.transcribe(temp_filename)
    timing["transcribe_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    question = result.get("text", "").strip()

    # Clean up the temporary file immediately
    if os.path.exists(temp_filename):
        os.remove(temp_filename)

    if not question:
        timing["server_total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        return {"question": "", "answer": "I couldn't hear or understand the audio.",
                "ok": False, "error": "empty_transcription", "timing": timing}

    print(f"NAO Asked: '{question}' -> Querying RAG Database...")

    ok, error = True, None
    try:
        # 3a. CONDENSE -- only when there's prior history to fold in; with
        # no history, the raw question goes straight to the retriever, same
        # as create_history_aware_retriever's own branch did.
        t0 = time.perf_counter()
        if chat_history:
            # stats=timing so a failing call's attempt count lands in the
            # response even when invoke_with_retry ultimately raises --
            # it's updated before each attempt, not just on success.
            raw_condensed = str(invoke_with_retry(
                condense_chain, {"input": question, "chat_history": chat_history},
                stats=timing,
            ))
            # condensed_chars/condensed_question always log the model's RAW
            # output, even when CHANGE 3 below discards it -- otherwise we
            # can't tell whether CHANGE 1 (the prompt) actually fixed the
            # model's behaviour, or the guard is just papering over it.
            timing["condensed_chars"] = len(raw_condensed)
            timing["condensed_question"] = raw_condensed[:300].replace("\n", " ")

            # CHANGE 3: guard against answer-shaped output.
            if CONDENSE_GUARD and _looks_like_answer(raw_condensed):
                timing["condense_fallback"] = True
                condensed_question = question
            else:
                timing["condense_fallback"] = False
                condensed_question = raw_condensed
        else:
            condensed_question = question
            timing["condensed_chars"] = 0
            timing["condensed_question"] = ""
            timing["condense_fallback"] = ""
        timing["condense_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 3b. RETRIEVE -- whichever question came out of the condense step.
        t0 = time.perf_counter()
        docs = retriever.invoke(condensed_question)
        timing["retrieve_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 3c. GENERATE
        t0 = time.perf_counter()
        answer = invoke_with_retry(
            question_answer_chain,
            {"input": question, "chat_history": chat_history, "context": docs},
            stats=timing,
        )
        timing["generate_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        # "attempts" now holds whichever of condense/generate ran last;
        # same single-number semantics as before the split.
        timing["retrieval_plus_generation_ms"] = round(
            timing["condense_ms"] + timing["retrieve_ms"] + timing["generate_ms"], 1
        )

        # 4. Record this exchange in history for the NEXT question.
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        trim_history()

    except Exception as e:
        # Reconstruct from whatever stages completed before the failure, so
        # the field stays comparable with pre-split data either way.
        timing["retrieval_plus_generation_ms"] = round(
            sum(timing.get(k, 0) for k in ("condense_ms", "retrieve_ms", "generate_ms")), 1
        )
        print(f"RAG Chain Execution Error: {e}")
        answer = "Sorry, my brain is a bit overloaded right now. Could you ask that again?"
        # Still HTTP 200 so NAO keeps speaking the fallback line, but the
        # failure is now explicit in the JSON instead of hidden.
        ok, error = False, f"{type(e).__name__}: {e}"

    timing["server_total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return {"question": question, "answer": answer,
            "ok": ok, "error": error, "timing": timing}

if __name__ == "__main__":
    import uvicorn
    # Start the local server on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)