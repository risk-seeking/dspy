"""
Migration guide and examples for converting from the old OpenAIWebSearchTool
to the new dspy.Tool-based implementation.
"""

import asyncio
import dspy
from dspy.tools.openai_web_search import (
    create_openai_web_search_tool,
    openai_web_search,
    openai_web_search_sync,
    OpenAIToolParams,
    OpenAIResponseParams,
    OpenAIWebSearchTool  # Backward compatibility wrapper
)


def old_way_example():
    """Example of how the tool was used before (still works with backward compatibility)."""
    print("=== OLD WAY (still supported) ===")
    
    search_tool = OpenAIWebSearchTool(
        api_key="your-api-key",
        model="gpt-5",
        default_tool_params={"max_num_results": 5},
        default_response_params={"temperature": 0.1}
    )
    
    
    
    print("Old way example created (commented out to avoid API calls)")


async def new_way_example():
    """Example of the new recommended approaches."""
    print("\n=== NEW WAY (recommended) ===")
    
    print("1. Direct function usage:")
    
    
    
    print("   - Use openai_web_search() for async")
    print("   - Use openai_web_search_sync() for sync")
    
    print("\n2. Create a configured DSPy Tool:")
    
    search_tool = create_openai_web_search_tool(
        api_key="your-api-key",
        default_tool_params={"max_num_results": 5},
        default_response_params={"temperature": 0.1}
    )
    
    react_agent = dspy.ReAct(
        signature="question -> answer",
        tools=[search_tool],
        max_iters=5
    )
    
    print("   - Tool created and ready for ReAct")
    print("   - Can also be used manually with tool(query='...')")
    
    print("\n3. Multiple tools with ReAct:")
    
    def get_weather(city: str) -> str:
        """Get weather information for a city (mock implementation)."""
        return f"The weather in {city} is sunny and 22°C"
    
    weather_tool = dspy.Tool(get_weather)
    
    multi_tool_agent = dspy.ReAct(
        signature="question -> answer",
        tools=[search_tool, weather_tool],
        max_iters=5
    )
    
    print("   - Multiple tools can work together")
    print("   - ReAct automatically chooses the right tool")


def migration_checklist():
    """Checklist for migrating existing code."""
    print("\n=== MIGRATION CHECKLIST ===")
    
    checklist = [
        "✓ Replace 'from your_module import OpenAIWebSearchTool' with imports from dspy.tools.openai_web_search",
        "✓ For new code: Use create_openai_web_search_tool() instead of OpenAIWebSearchTool()",
        "✓ For ReAct: Pass the tool directly to tools=[] parameter",
        "✓ For complex parameters: Use OpenAIToolParams and OpenAIResponseParams Pydantic models",
        "✓ For async code: Prefer the async functions over sync wrappers",
        "✓ Test that your ReAct agents can still call the tool correctly",
        "✓ Update any custom error handling to work with the new function-based approach"
    ]
    
    for item in checklist:
        print(f"  {item}")
    
    print("\n=== BENEFITS OF NEW APPROACH ===")
    benefits = [
        "✓ Better integration with DSPy's tool ecosystem",
        "✓ Automatic compatibility with ReAct framework",
        "✓ Cleaner function-based architecture",
        "✓ Better type safety with Pydantic models",
        "✓ More flexible parameter handling",
        "✓ Easier testing and mocking",
        "✓ Consistent with other DSPy tools"
    ]
    
    for benefit in benefits:
        print(f"  {benefit}")


async def main():
    """Run the migration examples."""
    print("OpenAI Web Search Tool - Migration Guide")
    print("=" * 50)
    
    old_way_example()
    await new_way_example()
    migration_checklist()
    
    print("\n" + "=" * 50)
    print("Migration guide complete!")


if __name__ == "__main__":
    asyncio.run(main())
