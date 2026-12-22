"""Manager AI Assistant - Streamlit chat app with function calling.

Covers:
  Task 1: Chatbot (human-like English chat via the DeepSeek API)
  Task 3: Assistant feature (function calling -> data analysis tools + ML prediction)

Run:
    streamlit run app.py

API key: put DEEPSEEK_API_KEY in a .env file (see .env.example)
or type it in the sidebar.
"""

import json  # Imports json to parse tool arguments and serialise tool results.
import os  # Imports os to read environment variables (API key).
from pathlib import Path  # Imports Path for OS-independent file paths.

import streamlit as st  # Imports Streamlit to build the chat web interface.
from dotenv import load_dotenv  # Imports load_dotenv to read variables from the .env file.
from openai import OpenAI  # Imports the OpenAI SDK client (DeepSeek exposes an OpenAI-compatible API).

import tools  # Imports the local tools module (the 6 assistant tools and their schemas).

load_dotenv()  # Loads the variables from the .env file into the environment.

BASE_DIR = Path(__file__).resolve().parent  # Absolute path of the project folder.
ARTIFACTS_DIR = BASE_DIR / "artifacts"  # Folder where model metrics and generated charts are stored.

PROVIDERS = {  # Keeps the DeepSeek configuration in one dictionary.
    "DeepSeek": {  # Configuration entry for DeepSeek.
        "base_url": "https://api.deepseek.com",  # DeepSeek API endpoint (OpenAI-compatible).
        "model": "deepseek-chat",  # Default model name.
        "env": "DEEPSEEK_API_KEY",  # Name of the environment variable holding the API key.
    },
}

SYSTEM_PROMPT = """You are a friendly, professional AI assistant for an HR manager at a company.
You help the manager understand employee data and predict employee attrition.

RULES:
1. Always reply in natural, professional English, like a helpful human assistant.
2. For ANY question about the employee dataset, statistics, comparisons, charts, trends or
   predictions, you MUST call the appropriate tool first. NEVER invent or guess numbers.
3. Use only the numbers returned by the tools. If a tool returns an error, explain the valid
   options from the error message and ask the user to choose.
4. After gathering tool results, summarise them for a manager: key numbers, what they mean,
   and 1-2 practical recommendations. Keep answers concise (a short paragraph or bullet points).
5. For general questions not related to the dataset (greetings, definitions, advice), answer directly.
6. If the user asks for a chart, call create_chart; the chart image is shown in the chat automatically."""

MAX_TOOL_ROUNDS = 4  # Maximum number of LLM round-trips per user message (prevents infinite tool loops).

DEMO_QUESTIONS = [  # Example questions displayed in the sidebar to guide the manager.
    "Give me an overview of the employee dataset.",
    "Which department has the highest attrition rate?",
    "Show me attrition by OverTime as a chart.",
    "What is the average monthly income of employees who left vs stayed?",
    "Which factors drive attrition the most?",
    "Predict attrition for a 30-year-old Sales Executive in Sales who works overtime and earns 3000 per month.",
]


def get_client(provider: str, api_key: str) -> OpenAI:
    """Create and return an API client for the given provider and API key."""
    cfg = PROVIDERS[provider]  # Looks up the provider configuration.
    if cfg["base_url"]:  # If the provider needs a custom base URL...
        return OpenAI(api_key=api_key, base_url=cfg["base_url"])  # ...creates the client pointing at DeepSeek.
    return OpenAI(api_key=api_key)  # Otherwise creates the standard OpenAI client.


def run_agent(client: OpenAI, model: str, history: list, user_text: str):
    """Run one conversation turn with the function-calling loop.

    Returns (assistant_text, tool_events) where tool_events is a list of
    {"name", "args", "result"} dicts for display.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [  # Builds the message list: system prompt + past turns + new question.
        {"role": "user", "content": user_text}  # Appends the user's new message.
    ]
    tool_events = []  # Keeps a log of every tool call for display in the UI.

    for _ in range(MAX_TOOL_ROUNDS):  # Repeats the LLM call up to MAX_TOOL_ROUNDS times.
        resp = client.chat.completions.create(  # Sends the conversation to the LLM.
            model=model,  # Model name to use.
            messages=messages,  # Full conversation so far.
            tools=tools.TOOL_SCHEMAS,  # Tells the LLM which Python tools it may call.
            temperature=0.2,  # Low temperature for more deterministic, factual answers.
        )
        msg = resp.choices[0].message  # Extracts the assistant message from the response.

        if not msg.tool_calls:  # If the LLM did not request any tool call...
            return (msg.content or ""), tool_events  # ...returns its final text answer and the tool log.

        # Append the assistant message that requested the tool calls
        messages.append({  # Adds the assistant's tool request to the conversation history.
            "role": "assistant",  # Marks the message as coming from the assistant.
            "content": msg.content or "",  # Keeps any text the assistant sent with the request.
            "tool_calls": [  # Serialises every requested tool call.
                {
                    "id": tc.id,  # Unique id of the tool call.
                    "type": "function",  # Tool call type is always "function".
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},  # Tool name and JSON arguments.
                }
                for tc in msg.tool_calls  # Loops over all requested tool calls.
            ],
        })

        # Execute every requested tool and send the results back to the model
        for tc in msg.tool_calls:  # Loops over each tool call requested by the LLM.
            name = tc.function.name  # Gets the requested tool name.
            try:  # Tries to parse the JSON arguments...
                args = json.loads(tc.function.arguments or "{}")  # ...falling back to an empty dict if arguments are missing.
            except json.JSONDecodeError:  # If the arguments are not valid JSON...
                args = {}  # ...uses an empty argument dict.
            result = tools.execute_tool(name, args)  # Runs the actual Python tool safely.
            tool_events.append({"name": name, "args": args, "result": result})  # Records the call for the UI.
            messages.append({  # Sends the tool result back to the LLM.
                "role": "tool",  # Marks the message as a tool result.
                "tool_call_id": tc.id,  # Links the result to the specific tool call.
                "content": json.dumps(result, default=str)[:6000],  # Serialises the result and truncates very long output.
            })

    return ("Sorry, I could not complete that request within the tool-call limit.",  # Fallback answer if the loop limit is hit.
            tool_events)  # Returns the fallback text and the tool log.


def render_tool_events(events: list):
    """Display each tool call as a collapsible block and render chart images inline."""
    for ev in events:  # Loops over every recorded tool call.
        with st.expander(f"Tool called: {ev['name']}"):  # Collapsible box named after the tool.
            st.caption("Arguments")  # Caption above the arguments.
            st.code(json.dumps(ev["args"], indent=2, ensure_ascii=False), language="json")  # Shows the arguments as JSON.
            st.caption("Result")  # Caption above the result.
            res = ev["result"]  # Gets the tool result.
            st.code(json.dumps(res, indent=2, ensure_ascii=False, default=str)[:3000], language="json")  # Shows the result as JSON.
        # Show chart images directly in the chat (outside the collapsed expander)
        res = ev["result"]  # Gets the tool result again for the image check.
        image_path = res.get("image_path") if isinstance(res, dict) else None  # Reads the image path if the tool produced a chart.
        if image_path:  # If the result contains an image path...
            full_path = BASE_DIR / image_path  # ...builds the absolute path to the image.
            if full_path.exists():  # If the image file exists...
                st.image(str(full_path), caption=res.get("description", ""), width="stretch")  # ...displays the chart in the chat.


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Manager AI Assistant", layout="wide")  # Sets the browser tab title and wide page layout.
st.title("Manager AI Assistant")  # Shows the main page title.
st.caption("AIGW201 coursework MVP — chat + data analysis + ML prediction via function calling")  # Shows a short subtitle.

with st.sidebar:  # Everything inside this block is placed in the left sidebar.
    st.header("Settings")  # Sidebar heading.
    provider = "DeepSeek"  # Uses the DeepSeek provider.
    cfg = PROVIDERS[provider]  # Gets the DeepSeek configuration.
    default_key = os.getenv(cfg["env"], "")  # Reads the API key from the environment (loaded from .env).
    api_key = st.text_input(f"DeepSeek API key ({cfg['env']})", value=default_key, type="password")  # Password input for the API key.
    model = st.text_input("Model", value=cfg["model"])  # Text input to change the model name.

    if st.button("Clear chat", width="stretch"):  # If the user clicks the clear button...
        st.session_state.messages = []  # ...empties the stored conversation.
        st.rerun()  # ...and reruns the app to refresh the screen.

    st.divider()  # Draws a horizontal divider line.
    st.subheader("Dataset and model")  # Sidebar subheading.
    st.markdown(  # Shows a short dataset/model summary list.
        "- **Dataset:** IBM HR Employee Attrition (1,470 employees)\n"  # Dataset description line.
        "- **Target:** Attrition (Yes/No)\n"  # Target description line.
        "- **Model:** Logistic Regression & Random Forest\n"  # Model description line.
        "- **Tools:** overview, column stats, group analysis, chart, prediction, top factors"  # Tools description line.
    )
    metrics_path = ARTIFACTS_DIR / "metrics.json"  # Path to the saved model metrics file.
    if metrics_path.exists():  # If the metrics file exists...
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))  # ...loads it.
        best = metrics["best_model"]  # Gets the name of the best model.
        bm = metrics["models"][best]  # Gets the metrics of the best model.
        st.success(  # Shows a green success box with the best model summary.
            f"Best model: **{best}**\n\n"  # Best model name.
            f"ROC-AUC: {bm['roc_auc']:.3f} · F1: {bm['f1']:.3f} · "  # ROC-AUC and F1.
            f"Recall: {bm['recall']:.3f} · Accuracy: {bm['accuracy']:.3f}"  # Recall and accuracy.
        )
    else:  # If the metrics file is missing...
        st.warning("Run `python train_model.py` first to create the model artifacts.")  # ...warns the user to train first.

    st.divider()  # Draws another horizontal divider line.
    st.subheader("Try asking")  # Sidebar subheading for example questions.
    for q in DEMO_QUESTIONS:  # Loops over the demo questions.
        st.markdown(f"- {q}")  # Shows each question as a bullet point.

if "messages" not in st.session_state:  # If this is the first run in this session...
    st.session_state.messages = []  # ...initialises an empty conversation list.

if not st.session_state.messages:  # If the conversation is still empty...
    with st.chat_message("assistant"):  # ...renders an assistant chat bubble.
        st.markdown(  # Shows the welcome message.
            "Hello! I'm your HR assistant. I can analyse the employee attrition dataset, "  # First line of welcome message.
            "create charts, and predict attrition risk using a trained ML model. "  # Second line of welcome message.
            "What would you like to know?"  # Closing question.
        )

# Render conversation history
for m in st.session_state.messages:  # Loops over every stored message.
    with st.chat_message(m["role"]):  # Renders a bubble for the message role (user/assistant).
        st.markdown(m["content"])  # Shows the message text.
        if m["role"] == "assistant" and m.get("tool_events"):  # If it is an assistant message that used tools...
            render_tool_events(m["tool_events"])  # ...shows the tool call blocks and charts.

# Chat input
prompt = st.chat_input("Ask about the employee data or attrition prediction...")  # Shows the chat input box at the bottom.
if prompt:  # If the user submitted a message...
    st.session_state.messages.append({"role": "user", "content": prompt})  # Stores the user message.
    with st.chat_message("user"):  # Renders the user chat bubble.
        st.markdown(prompt)  # Shows the user's text.

    if not api_key:  # If no API key is available...
        with st.chat_message("assistant"):  # ...renders an assistant bubble.
            st.error(f"Missing API key. Set {cfg['env']} in .env or enter it in the sidebar.")  # Shows an error message.
    else:  # Otherwise the API key exists...
        with st.chat_message("assistant"):  # ...renders an assistant chat bubble.
            history = [  # Builds the text conversation history for the LLM.
                {"role": m["role"], "content": m["content"]}  # Keeps only role and content for each message.
                for m in st.session_state.messages[:-1]  # Excludes the current user message (added separately).
                if m["role"] in ("user", "assistant")  # Keeps only user and assistant messages.
            ]
            try:  # Tries to call the LLM...
                with st.spinner("Thinking..."):  # Shows a loading spinner while waiting.
                    client = get_client(provider, api_key)  # Creates the DeepSeek API client.
                    reply, tool_events = run_agent(client, model, history, prompt)  # Runs the chat + function-calling loop.
            except Exception as exc:  # If the API call fails...
                reply = f"API error: {exc}"  # ...turns the exception into a readable reply.
                tool_events = []  # ...and clears tool events.

            st.markdown(reply)  # Displays the assistant's answer.
            if tool_events:  # If tools were called...
                render_tool_events(tool_events)  # ...displays the tool blocks and charts.

        st.session_state.messages.append({  # Stores the assistant message for future turns (memory).
            "role": "assistant",  # Marks the message as assistant.
            "content": reply,  # Stores the answer text.
            "tool_events": tool_events,  # Stores the tool call log for re-display.
        })
