"""Entry point to run the HR Agent.

Usage:
    Option 1 (recommended): Use ADK dev UI
        cd thesis_final
        adk web

    Option 2: Run from terminal
        cd thesis_final
        adk run hr_agent

    Option 3: Run this script directly (programmatic)
        python run_agent.py
"""

import asyncio

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from hr_agent.agent import root_agent

APP_NAME = "hr_screening"
USER_ID = "user_1"
SESSION_ID = "session_1"


async def main():
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    runner = Runner(
        agent=root_agent, app_name=APP_NAME, session_service=session_service
    )

    print("=" * 60)
    print("HR Screening Agent")
    print("Γράψε 'exit' για έξοδο")
    print("=" * 60)
    print()

    while True:
        user_input = input("Εσύ: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Αντίο!")
            break

        content = types.Content(
            role="user", parts=[types.Part(text=user_input)]
        )

        events = runner.run_async(
            user_id=USER_ID, session_id=SESSION_ID, new_message=content
        )

        async for event in events:
            if event.is_final_response():
                if event.content and event.content.parts:
                    response_text = event.content.parts[0].text
                    print(f"\nAgent: {response_text}\n")


if __name__ == "__main__":
    asyncio.run(main())
