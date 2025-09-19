# file: agent_system.py
from typing import TypedDict, List, Dict, Any
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import time, json, uuid, sqlite3, os
import configs
# ---- CONFIG ----
MODEL = "gpt-4o-mini"   # пример
CONFIDENCE_THRESHOLD = 0.6

llm = configs.supervisor_llm

# ---- State type ----
class State(TypedDict):
    session_id: str
    user_id: str
    messages: List[Dict[str,Any]]
    query: str
    category: str
    response: str
    end: bool
    metadata: Dict[str, Any]

# ---- Storage helpers (JSON fallback) ----
STORAGE_DIR = "sessions"
os.makedirs(STORAGE_DIR, exist_ok=True)

def save_session(session_id: str, state: Dict):
    path = os.path.join(STORAGE_DIR, f"{session_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def load_session(session_id: str):
    path = os.path.join(STORAGE_DIR, f"{session_id}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

# ---- Utility: call LLM and record minimal usage ----
def llm_call(messages):
    start = time.time()
    # In this example llm.invoke expects list of dicts (role/content) or a string depending on your LangChain wrapper
    resp = llm.invoke(messages)
    duration = time.time() - start
    return {"content": resp.content, "duration": duration}

# ---- Nodes ----
def add_user_message(state: State):
    msg = {"role": "user", "content": state["query"], "ts": time.time()}
    state["messages"].append(msg)
    return {"messages": state["messages"]}

def router_node(state: State):
    # Fast path rule-based checks
    text = state["query"].lower()
    # simple rules
    if any(x in text for x in ["счет", "оплата", "вернуть деньги", "списали"]):
        return {"category":"СУПЕРВИЗОР", "intent":"billing_issue", "confidence": 0.9}
    if any(x in text for x in ["купить", "тариф", "цена", "акция"]):
        return {"category":"ПРОДАЖИ", "intent":"pricing_question", "confidence": 0.9}
    if any(x in text for x in ["не работает", "ошибка", "краш", "завис"]):
        return {"category":"ТЕХПОДДЕРЖКА", "intent":"tech_issue", "confidence": 0.85}

    # Otherwise LLM classification
    prompt = [
        {"role":"system", "content": "Ты классификатор запросов - выдавай JSON"},
        {"role":"user", "content": f"History: {state['messages']}\nLast: {state['query']}\nRespond with JSON: {{'category':'...','intent':'...','confidence':0.0}}"}
    ]
    resp = llm_call(prompt)
    try:
        parsed = json.loads(resp["content"])
        # normalize category
        cat = parsed.get("category", "").upper()
        return {"category": cat, "intent": parsed.get("intent",""), "confidence": float(parsed.get("confidence",0.0))}
    except Exception:
        # fallback
        return {"category":"ТЕХПОДДЕРЖКА", "intent":"unknown", "confidence":0.3}

def support_agent(state: State):
    system = {"role":"system","content":"Ты — агент техподдержки. Дай понятный, краткий ответ. Если нужно, задавай уточняющие вопросы."}
    messages = state["messages"] + [system, {"role":"user","content": state["query"]}]
    resp = llm_call(messages)
    # append assistant message to history
    state["messages"].append({"role":"assistant","content": resp["content"], "ts": time.time(), "agent":"support"})
    return {"response": resp["content"], "messages": state["messages"], "agent_result":{"status":"maybe_resolved"}}

def sales_agent(state: State):
    system = {"role":"system","content":"Ты — агент продаж. Предлагай продукты/тарифы."}
    messages = state["messages"] + [system, {"role":"user","content": state["query"]}]
    resp = llm_call(messages)
    state["messages"].append({"role":"assistant","content": resp["content"], "ts": time.time(), "agent":"sales"})
    return {"response": resp["content"], "messages": state["messages"], "agent_result":{"status":"info_provided"}}

def supervisor_agent(state: State):
    system = {"role":"system","content":"Ты — супервизор. Оцени и при необходимости эскалируй."}
    messages = state["messages"] + [system]
    resp = llm_call(messages)
    state["messages"].append({"role":"assistant","content": resp["content"], "ts": time.time(), "agent":"supervisor"})
    # supervisor decides action
    # For demo parse if contains "escalate" keyword
    action="approve"
    if "escalate" in resp["content"].lower():
        action="escalate_to_human"
    return {"response": resp["content"], "messages": state["messages"], "supervisor_action": action}

def check_end(state: State):
    prompt = [
        {"role":"system", "content":"Реши, завершён ли диалог. Ответь ONLY YES or NO"},
        {"role":"user", "content": f"History: {state['messages']}\nReturn YES or NO"}
    ]
    resp = llm_call(prompt)
    ans = resp["content"].strip().upper()
    return {"end": True if "YES" in ans else False}

# ---- Build graph ----
graph = StateGraph(State)
graph.add_node("add_user_message", add_user_message)
graph.add_node("router", router_node)
graph.add_node("support", support_agent)
graph.add_node("sales", sales_agent)
graph.add_node("supervisor", supervisor_agent)
graph.add_node("check_end", check_end)

graph.set_entry_point("add_user_message")
graph.add_edge("add_user_message", "router")

def route_decision(state: State):
    cat = state.get("category","").upper()
    if cat in ("ТЕХПОДДЕРЖКА","TECH","SUPPORT","TECHNICAL"):
        return "support"
    if cat in ("ПРОДАЖИ","SALES"):
        return "sales"
    if cat in ("СУПЕРВИЗОР","SUPERVISOR","BILLING"):
        return "supervisor"
    return "support"

graph.add_conditional_edges("router", route_decision, ["support","sales","supervisor"])
graph.add_edge("support", "check_end")
graph.add_edge("sales", "check_end")
graph.add_edge("supervisor", "check_end")

def continue_or_end(state: State):
    return END if state.get("end", False) else "add_user_message"

graph.add_conditional_edges("check_end", continue_or_end, [END, "add_user_message"])

app = graph.compile()

# ---- Public function to run single chat turn ----
def process_turn(session_id: str, user_id: str, user_input: str):
    session = load_session(session_id) or {"session_id": session_id, "user_id": user_id, "messages": [], "metadata": {}, "end": False}
    state = {
        "session_id": session_id,
        "user_id": user_id,
        "messages": session["messages"],
        "query": user_input,
        "category": "",
        "response": "",
        "end": session.get("end", False),
        "metadata": session.get("metadata", {})
    }
    result = app.invoke(state)
    # merge results back into session
    session.update(result)
    save_session(session_id, session)
    # lightweight log
    return {"response": result.get("response"), "category": result.get("category"), "end": result.get("end", False)}
