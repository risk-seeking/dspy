from __future__ import annotations

import asyncio
import os
from typing import Any, Optional
from functools import partial

import httpx
import pydantic
from pydantic import BaseModel

import dspy


class OpenAIToolParams(BaseModel):
    """Parameters specific to the OpenAI web search tool."""
    max_num_results: Optional[int] = None
    max_iterations: Optional[int] = None
    seed_strategy: Optional[str] = None
    alpha: Optional[float] = None
    initial_seed_multiplier: Optional[int] = None
    vector_store_ids: Optional[list[str]] = None
    filters: Optional[dict[str, Any]] = None
    include_domains: Optional[list[str]] = None
    exclude_domains: Optional[list[str]] = None
    time_range: Optional[str] = None
    recency: Optional[str] = None
    region: Optional[str] = None
    language: Optional[str] = None


class OpenAIResponseParams(BaseModel):
    """Parameters for the OpenAI response configuration."""
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    response_format: Optional[dict[str, Any]] = None
    metadata: Optional[dict[str, Any]] = None
    reasoning: Optional[dict[str, str]] = None


async def openai_web_search(
    query: str,
    instructions: Optional[str] = None,
    tool_params: Optional[OpenAIToolParams] = None,
    response_params: Optional[OpenAIResponseParams] = None,
    tool_choice: Optional[str | dict[str, Any]] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-5",
    tool_type: str = "web_search",
    base_url: str = "https://api.openai.com/v1",
    organization: Optional[str] = None,
    project: Optional[str] = None,
    timeout: float = 60.0
) -> dict[str, Any]:
    """
    Call OpenAI's Responses API with GPT-5 web/agentic search capabilities.
    
    This function provides access to OpenAI's web search tool through the Responses API,
    allowing you to perform web searches with GPT-5's agentic capabilities. It returns
    the raw JSON response from OpenAI without post-processing.
    
    Args:
        query: The search query or input text to process
        instructions: Optional instructions to guide the search behavior
        tool_params: Tool-specific parameters like max_num_results, max_iterations, etc.
        response_params: Response-level parameters like temperature, max_output_tokens, etc.
        tool_choice: Tool choice control, typically 'auto' for automatic selection
        api_key: OpenAI API key (defaults to OPENAI_API_KEY environment variable)
        model: Model to use for the search (default: gpt-5)
        tool_type: Type of search tool ('web_search' or 'agentic_search')
        base_url: OpenAI API base URL
        organization: OpenAI organization ID for billing
        project: OpenAI project ID for organization
        timeout: Request timeout in seconds
        
    Returns:
        Raw JSON response from OpenAI's Responses API containing search results
        
    Raises:
        RuntimeError: If no API key is provided
        httpx.HTTPStatusError: If the API request fails
        
    Example:
        ```python
        import asyncio
        from dspy.tools.openai_web_search import openai_web_search, OpenAIToolParams
        
        async def search_example():
            result = await openai_web_search(
                query="What is the weather in Tokyo?",
                tool_params=OpenAIToolParams(max_num_results=5),
                instructions="Focus on current weather conditions"
            )
            return result
            
        result = asyncio.run(search_example())
        ```
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI web search")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if organization:
        headers["OpenAI-Organization"] = organization
    if project:
        headers["OpenAI-Project"] = project
    
    tool_spec = {"type": tool_type}
    if tool_params:
        tool_spec.update(tool_params.model_dump(exclude_none=True))
    
    payload = {
        "model": model,
        "input": query,
        "tools": [tool_spec],
    }
    
    if instructions is not None:
        payload["instructions"] = instructions
    
    if response_params:
        payload.update(response_params.model_dump(exclude_none=True))
    
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    else:
        payload["tool_choice"] = "auto"
    
    url = f"{base_url.rstrip('/')}/responses"
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def openai_web_search_sync(
    query: str,
    instructions: Optional[str] = None,
    tool_params: Optional[OpenAIToolParams] = None,
    response_params: Optional[OpenAIResponseParams] = None,
    tool_choice: Optional[str | dict[str, Any]] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-5",
    tool_type: str = "web_search",
    base_url: str = "https://api.openai.com/v1",
    organization: Optional[str] = None,
    project: Optional[str] = None,
    timeout: float = 60.0
) -> dict[str, Any]:
    """
    Synchronous wrapper for openai_web_search.
    
    This function provides the same functionality as openai_web_search but runs
    synchronously by using asyncio.run() internally.
    
    Args:
        Same as openai_web_search()
        
    Returns:
        Same as openai_web_search()
        
    Example:
        ```python
        from dspy.tools.openai_web_search import openai_web_search_sync, OpenAIToolParams
        
        result = openai_web_search_sync(
            query="What is the weather in Tokyo?",
            tool_params=OpenAIToolParams(max_num_results=5)
        )
        ```
    """
    return asyncio.run(openai_web_search(
        query=query,
        instructions=instructions,
        tool_params=tool_params,
        response_params=response_params,
        tool_choice=tool_choice,
        api_key=api_key,
        model=model,
        tool_type=tool_type,
        base_url=base_url,
        organization=organization,
        project=project,
        timeout=timeout
    ))


def create_openai_web_search_tool(
    api_key: Optional[str] = None,
    model: str = "gpt-5",
    tool_type: str = "web_search",
    base_url: str = "https://api.openai.com/v1",
    organization: Optional[str] = None,
    project: Optional[str] = None,
    default_tool_params: Optional[dict[str, Any]] = None,
    default_response_params: Optional[dict[str, Any]] = None,
    timeout: float = 60.0,
    use_async: bool = True
) -> dspy.Tool:
    """
    Create a DSPy Tool for OpenAI web search with pre-configured defaults.
    
    This factory function creates a dspy.Tool instance that wraps the OpenAI web search
    functionality, making it easy to use with DSPy's ReAct framework or manual tool handling.
    
    Args:
        api_key: OpenAI API key (defaults to OPENAI_API_KEY environment variable)
        model: Model to use for searches (default: gpt-5)
        tool_type: Type of search tool ('web_search' or 'agentic_search')
        base_url: OpenAI API base URL
        organization: OpenAI organization ID
        project: OpenAI project ID
        default_tool_params: Default tool parameters to merge with call-time parameters
        default_response_params: Default response parameters to merge with call-time parameters
        timeout: Request timeout in seconds
        use_async: Whether to use the async version (recommended: True)
        
    Returns:
        A dspy.Tool instance ready for use with ReAct or manual tool handling
        
    Example:
        ```python
        import dspy
        from dspy.tools.openai_web_search import create_openai_web_search_tool
        
        search_tool = create_openai_web_search_tool(
            default_tool_params={"max_num_results": 5},
            default_response_params={"temperature": 0.1}
        )
        
        react_agent = dspy.ReAct(
            signature="question -> answer",
            tools=[search_tool],
            max_iters=5
        )
        
        result = react_agent(question="What's the weather in Tokyo?")
        ```
    """
    default_tool_params_obj = None
    if default_tool_params:
        default_tool_params_obj = OpenAIToolParams(**default_tool_params)
    
    default_response_params_obj = None
    if default_response_params:
        default_response_params_obj = OpenAIResponseParams(**default_response_params)
    
    base_func = openai_web_search if use_async else openai_web_search_sync
    
    configured_func = partial(
        base_func,
        api_key=api_key,
        model=model,
        tool_type=tool_type,
        base_url=base_url,
        organization=organization,
        project=project,
        timeout=timeout
    )
    
    if use_async:
        async def tool_wrapper(
            query: str,
            instructions: Optional[str] = None,
            tool_params: Optional[OpenAIToolParams] = None,
            response_params: Optional[OpenAIResponseParams] = None,
            tool_choice: Optional[str | dict[str, Any]] = None,
        ) -> dict[str, Any]:
            merged_tool_params = default_tool_params_obj
            if tool_params:
                if default_tool_params_obj:
                    merged_data = default_tool_params_obj.model_dump()
                    merged_data.update(tool_params.model_dump(exclude_none=True))
                    merged_tool_params = OpenAIToolParams(**merged_data)
                else:
                    merged_tool_params = tool_params
            
            merged_response_params = default_response_params_obj
            if response_params:
                if default_response_params_obj:
                    merged_data = default_response_params_obj.model_dump()
                    merged_data.update(response_params.model_dump(exclude_none=True))
                    merged_response_params = OpenAIResponseParams(**merged_data)
                else:
                    merged_response_params = response_params
            
            return await configured_func(
                query=query,
                instructions=instructions,
                tool_params=merged_tool_params,
                response_params=merged_response_params,
                tool_choice=tool_choice
            )
    else:
        def tool_wrapper(
            query: str,
            instructions: Optional[str] = None,
            tool_params: Optional[OpenAIToolParams] = None,
            response_params: Optional[OpenAIResponseParams] = None,
            tool_choice: Optional[str | dict[str, Any]] = None,
        ) -> dict[str, Any]:
            merged_tool_params = default_tool_params_obj
            if tool_params:
                if default_tool_params_obj:
                    merged_data = default_tool_params_obj.model_dump()
                    merged_data.update(tool_params.model_dump(exclude_none=True))
                    merged_tool_params = OpenAIToolParams(**merged_data)
                else:
                    merged_tool_params = tool_params
            
            merged_response_params = default_response_params_obj
            if response_params:
                if default_response_params_obj:
                    merged_data = default_response_params_obj.model_dump()
                    merged_data.update(response_params.model_dump(exclude_none=True))
                    merged_response_params = OpenAIResponseParams(**merged_data)
                else:
                    merged_response_params = response_params
            
            return configured_func(
                query=query,
                instructions=instructions,
                tool_params=merged_tool_params,
                response_params=merged_response_params,
                tool_choice=tool_choice
            )
    
    return dspy.Tool(
        func=tool_wrapper,
        name="openai_web_search",
        desc="Search the web using OpenAI's GPT-5 web search capabilities. Returns comprehensive search results with analysis."
    )


class OpenAIWebSearchTool:
    """
    Backward compatibility wrapper for the original OpenAIWebSearchTool class.
    
    This class provides the same interface as the original dspy.Module-based implementation
    but internally uses the new dspy.Tool architecture. This allows existing code to
    continue working while benefiting from the new tool system.
    
    For new code, consider using create_openai_web_search_tool() directly or the
    standalone functions openai_web_search() and openai_web_search_sync().
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        model: str = "gpt-5",
        tool_type: str = "web_search",
        base_url: str = "https://api.openai.com/v1",
        organization: Optional[str] = None,
        project: Optional[str] = None,
        default_tool_params: Optional[dict[str, Any]] = None,
        default_response_params: Optional[dict[str, Any]] = None,
        timeout: float = 60.0,
    ) -> None:
        """Initialize the OpenAI web search tool with the same interface as the original."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or ""
        self.model = model
        self.tool_type = tool_type
        self.base_url = base_url
        self.organization = organization
        self.project = project
        self.default_tool_params = dict(default_tool_params or {})
        self.default_response_params = dict(default_response_params or {})
        self.timeout = timeout
        
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIWebSearchTool")
        
        self._tool = create_openai_web_search_tool(
            api_key=self.api_key,
            model=self.model,
            tool_type=self.tool_type,
            base_url=self.base_url,
            organization=self.organization,
            project=self.project,
            default_tool_params=self.default_tool_params,
            default_response_params=self.default_response_params,
            timeout=self.timeout,
            use_async=True
        )
    
    def forward(
        self,
        query: str,
        *,
        instructions: Optional[str] = None,
        tool_params: Optional[dict[str, Any]] = None,
        response_params: Optional[dict[str, Any]] = None,
        tool_choice: Optional[str | dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Synchronous call matching the original interface.
        
        Args:
            Same as the original forward() method
            
        Returns:
            Raw JSON response from OpenAI API
        """
        tool_params_obj = None
        if tool_params:
            tool_params_obj = OpenAIToolParams(**tool_params)
        
        response_params_obj = None
        if response_params:
            response_params_obj = OpenAIResponseParams(**response_params)
        
        return openai_web_search_sync(
            query=query,
            instructions=instructions,
            tool_params=tool_params_obj,
            response_params=response_params_obj,
            tool_choice=tool_choice,
            api_key=self.api_key,
            model=self.model,
            tool_type=self.tool_type,
            base_url=self.base_url,
            organization=self.organization,
            project=self.project,
            timeout=self.timeout
        )
    
    async def aforward(
        self,
        query: str,
        *,
        instructions: Optional[str] = None,
        tool_params: Optional[dict[str, Any]] = None,
        response_params: Optional[dict[str, Any]] = None,
        tool_choice: Optional[str | dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Asynchronous call matching the original interface.
        
        Args:
            Same as the original aforward() method
            
        Returns:
            Raw JSON response from OpenAI API
        """
        tool_params_obj = None
        if tool_params:
            tool_params_obj = OpenAIToolParams(**tool_params)
        
        response_params_obj = None
        if response_params:
            response_params_obj = OpenAIResponseParams(**response_params)
        
        return await openai_web_search(
            query=query,
            instructions=instructions,
            tool_params=tool_params_obj,
            response_params=response_params_obj,
            tool_choice=tool_choice,
            api_key=self.api_key,
            model=self.model,
            tool_type=self.tool_type,
            base_url=self.base_url,
            organization=self.organization,
            project=self.project,
            timeout=self.timeout
        )
    
    def as_tool(self) -> dspy.Tool:
        """
        Get the underlying dspy.Tool instance.
        
        This allows the backward compatibility wrapper to be used with DSPy's
        ReAct framework and other tool-based systems.
        
        Returns:
            The underlying dspy.Tool instance
        """
        return self._tool
