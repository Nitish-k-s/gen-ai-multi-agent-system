import os
import logging
import google.cloud.logging
from dotenv import load_dotenv
from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.cloud import firestore

# --- Setup ---
cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()
load_dotenv()

model_name = os.getenv("MODEL")
project_id = os.getenv("PROJECT_ID")
db = firestore.Client(project=project_id)

# ─────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────

def save_request_to_firestore(tool_context: ToolContext, user_request: str) -> dict[str, str]:
    """Saves the user meeting request to Firestore."""
    doc_ref = db.collection("meeting_requests").document()
    doc_ref.set({"request": user_request, "status": "received"})
    tool_context.state["REQUEST"] = user_request
    tool_context.state["DOC_ID"] = doc_ref.id
    logging.info(f"[Firestore] Saved request: {user_request}")
    return {"status": "saved", "doc_id": doc_ref.id}


def extract_tasks(tool_context: ToolContext) -> dict[str, list]:
    """Extracts preparation tasks from the meeting request."""
    request = tool_context.state.get("REQUEST", "meeting")
    tasks = [
        f"Review materials related to: {request}",
        "Prepare talking points and agenda",
        "Set up presentation or demo environment",
        "Do a rehearsal run",
        "Send pre-meeting notes to attendees",
    ]
    tool_context.state["TASKS"] = tasks
    logging.info(f"[TaskAgent] Extracted {len(tasks)} tasks")
    return {"tasks": tasks}


def schedule_preparation_blocks(tool_context: ToolContext) -> dict[str, list]:
    """Schedules time blocks for preparation tasks."""
    tasks = tool_context.state.get("TASKS", [])
    schedule = []
    hours = ["8:00 AM", "9:00 AM", "10:00 AM", "11:00 AM", "12:00 PM"]
    for i, task in enumerate(tasks):
        block = f"{hours[i % len(hours)]} — {task}"
        schedule.append(block)
    tool_context.state["SCHEDULE"] = schedule
    logging.info(f"[CalendarAgent] Created {len(schedule)} time blocks")
    return {"schedule": schedule}


def retrieve_meeting_context(tool_context: ToolContext) -> dict[str, str]:
    """Retrieves relevant context and notes for the meeting."""
    request = tool_context.state.get("REQUEST", "")
    context_notes = (
        f"Meeting Topic: {request}\n"
        "Relevant Notes:\n"
        "- Previous meeting outcomes were positive\n"
        "- Key stakeholders prefer visual demos\n"
        "- Action items from last session are pending review\n"
        "- Budget discussion may come up — prepare numbers\n"
    )
    tool_context.state["CONTEXT"] = context_notes
    logging.info("[InfoAgent] Retrieved context notes")
    return {"context": context_notes}


def generate_final_plan(tool_context: ToolContext) -> dict[str, str]:
    """Combines tasks, schedule, and context into a final preparation plan."""
    tasks = tool_context.state.get("TASKS", [])
    schedule = tool_context.state.get("SCHEDULE", [])
    context = tool_context.state.get("CONTEXT", "")
    doc_id = tool_context.state.get("DOC_ID", "N/A")

    plan = (
        "\n"
        " SYNCAI MEETING PREP PLAN \n"
        "\n\n"
        f" TASKS:\n" + "\n".join(f"  {t}" for t in tasks) + "\n\n"
        f" SCHEDULE:\n" + "\n".join(f"  {s}" for s in schedule) + "\n\n"
        f" CONTEXT:\n{context}\n"
        f" Firestore Record ID: {doc_id}\n"
    )

    if doc_id != "N/A":
        db.collection("meeting_requests").document(doc_id).update({
            "final_plan": plan,
            "status": "completed"
        })
    logging.info("[ManagerAgent] Final plan generated")
    return {"plan": plan}


# ─────────────────────────────────────────
# AGENTS
# ─────────────────────────────────────────

task_agent = Agent(
    name="task_agent",
    model=model_name,
    description="Extracts preparation tasks from the meeting request.",
    instruction=(
        "You are the Task Agent. Your job is to extract a clear list of preparation tasks "
        "from the user's meeting request stored in state. Call extract_tasks() to do this."
    ),
    tools=[extract_tasks],
)

calendar_agent = Agent(
    name="calendar_agent",
    model=model_name,
    description="Schedules preparation time blocks for the meeting tasks.",
    instruction=(
        "You are the Calendar Agent. Your job is to create time blocks for each preparation task. "
        "Call schedule_preparation_blocks() to generate the schedule."
    ),
    tools=[schedule_preparation_blocks],
)

info_agent = Agent(
    name="info_agent",
    model=model_name,
    description="Retrieves relevant notes and context for the meeting.",
    instruction=(
        "You are the Info Agent. Your job is to retrieve relevant context and background notes "
        "for the meeting. Call retrieve_meeting_context() to fetch this information."
    ),
    tools=[retrieve_meeting_context],
)

manager_agent = Agent(
    name="manager_agent",
    model=model_name,
    description="Manager agent that coordinates all sub-agents to prepare a meeting.",
    instruction=(
        "You are the Manager Agent for SyncAI — a smart meeting preparation system. "
        "When a user gives you a meeting request like 'Prepare my project demo meeting tomorrow', "
        "follow these steps in order:\n"
        "1. Call save_request_to_firestore() to save and remember the request\n"
        "2. Transfer to task_agent to extract preparation tasks\n"
        "3. Transfer to calendar_agent to schedule time blocks\n"
        "4. Transfer to info_agent to retrieve meeting context\n"
        "5. Call generate_final_plan() to produce the complete preparation plan\n"
        "Always be helpful and structured in your responses."
    ),
    tools=[save_request_to_firestore, generate_final_plan],
    sub_agents=[task_agent, calendar_agent, info_agent],
)

root_agent = manager_agent