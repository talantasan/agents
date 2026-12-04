# %%
import os
import json
from openai import OpenAI, pydantic_function_tool
from openai.types.chat import ChatCompletionMessageParam
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
load_dotenv(override=True)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class GetWeather(BaseModel):
    """Get weather for a city, e.g., Bishkek"""
    city: str = Field(description="Name of the city")
    
    unit: Literal["celsius", "fahrenheit"] = Field(description="Unit of temperature")

def get_weather(params: GetWeather) -> dict:
    fake_weather_data = {
        "Bishkek": 24,
        "New York": 16,
        "Chicago": 20, 
        "Los Angeles": 22,
        "Naryn": 18,
    }
    
    return {
        params.city: fake_weather_data.get(params.city, 0) if params.unit == "celsius" else (fake_weather_data.get(params.city, 0) * 9/5 + 32)
    }

TOOLS = [
    pydantic_function_tool(GetWeather, name="get_weather", description="Get weather for a city")
] 

# print(get_weather(GetWeather(city="Osh", unit="celsius")))
user_prompt = "What is the weather in Bishkek and Chicago?"

messages: list[ChatCompletionMessageParam] = [
    {
        "role": "system",
        "content": 
            ("You are a helpful weather assistant. "
             "Use the get_weather tool to provide weather information for cities"
             ),
    },
    {
        "role": "user",
        "content": user_prompt,
    },
]


response = client.chat.completions.create(
    model="gpt-5.4-nano",
    messages=messages,
    tools=TOOLS
)

assistant_message = response.choices[0].message
# print(assistant_message.model_dump_json(indent=2))


if assistant_message.tool_calls:
    messages.append(
        {
            "role": "assistant",
            "content": assistant_message.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                }
                for call in assistant_message.tool_calls
            ]
        }
    )
    for call in assistant_message.tool_calls:
        if call.function.name == "get_weather":
            # Validate and parse the function arguments
            fn_args = GetWeather.model_validate_json(call.function.arguments)
            # print(f"Validated function arguments: {fn_args}")
            fn_result = get_weather(fn_args)
            
            # Return function result back to LLM
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(fn_result)
                }
            )
    final_response = client.chat.completions.create(
        model="gpt-5.4-nano",
        messages=messages,
    )
    print(final_response.choices[0].message.content)


    

# See the schema for the GetWeather model
# print(json.dumps(GetWeather(city="Bishkek", unit="celsius").model_json_schema(), indent=2)) 


# %%

fake_weather_data = {
        "Bishkek": 24,
        "New York": 16,
        "Chicago": 20, 
        "Los Angeles": 22,
        "Naryn": 18,
    }

print(fake_weather_data.get("Naryn", 0))
# %%
