from crewai import Agent, Task, Crew, LLM
import requests

fast_llm = LLM(model="ollama/qwen2.5:3b", base_url="http://localhost:11434")
smart_llm = LLM(model="ollama/qwen2.5-coder:7b", base_url="http://localhost:11434")

researcher = Agent(
    role="Research Specialist",
    goal="Find accurate information about any topic",
    backstory="You are an expert researcher who finds, cross-references, and summarises information concisely.",
    llm=fast_llm,
    verbose=False,
    allow_delegation=False
)

coder = Agent(
    role="Software Engineer",
    goal="Write, debug, and explain code in any language",
    backstory="You are a senior software engineer who writes clean working code.",
    llm=smart_llm,
    verbose=False,
    allow_delegation=False
)

scheduler = Agent(
    role="Personal Assistant",
    goal="Manage todo lists, reminders, and tasks",
    backstory="You are an organised assistant who tracks tasks and deadlines.",
    llm=fast_llm,
    verbose=False,
    allow_delegation=False
)

communicator = Agent(
    role="Communication Expert",
    goal="Draft emails, messages, and responses",
    backstory="You write clear appropriate messages in any tone required.",
    llm=fast_llm,
    verbose=False,
    allow_delegation=False
)

def run_crew_task(user_request):
    analyser_prompt = f"""The user said: "{user_request}"

Which agent should handle this? Choose exactly ONE word:
- researcher (for finding info, searching, answering questions)
- coder (for writing or fixing code)
- scheduler (for todo/reminder/calendar tasks)
- communicator (for drafting emails or messages)

Reply with ONE word only:"""

    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen2.5:3b", "prompt": analyser_prompt, "stream": False}
    )
    choice = r.json().get("response", "researcher").strip().lower()

    agent_map = {
        "researcher": researcher,
        "coder": coder,
        "scheduler": scheduler,
        "communicator": communicator
    }

    chosen = agent_map.get(choice, researcher)

    task = Task(
        description=user_request,
        agent=chosen,
        expected_output="A clear complete response to the user's request"
    )

    crew = Crew(agents=[chosen], tasks=[task], verbose=False)
    result = crew.kickoff()
    return str(result)
