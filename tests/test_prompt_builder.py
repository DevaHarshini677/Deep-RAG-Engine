
from core.prompt_builder import PromptBuilder

builder = PromptBuilder()

print("Initializing Prompt Builder...")

results = [
    {
        "text": (
            "Machine Learning allows systems "
            "to learn patterns from data."
        ),
        "metadata": {
            "source": "sample.txt",
            "page": None
        },
        "score": 0.85
    },
    {
        "text": (
            "Machine Learning is a subset "
            "of Artificial Intelligence."
        ),
        "metadata": {
            "source": "sample.pdf",
            "page": 1
        },
        "score": 0.80
    }
]

# Test context generation

context = builder.build_context(results)

assert "[Source 1]" in context
assert "[Source 2]" in context
assert "sample.txt" in context
assert "sample.pdf" in context
assert "Page: 1" in context

print("\nCONTEXT GENERATION TEST PASSED")

# Test prompt generation

query = "What is Machine Learning?"

prompt = builder.build_prompt(query, results)

assert query in prompt
assert context in prompt
assert "DOCUMENT CONTEXT:" in prompt
assert "USER QUESTION:" in prompt

print("\nPROMPT GENERATION TEST PASSED")

print("\nGenerated Prompt:")
print(prompt)

# Test empty context

empty_prompt = builder.build_prompt(query, [])

assert "No relevant context available." in empty_prompt

print("\nEMPTY CONTEXT TEST PASSED")

# Test empty query

try:
    builder.build_prompt("", results)

except ValueError:
    print("\nEMPTY QUERY TEST PASSED")

else:
    raise AssertionError(
        "Empty query should raise ValueError"
    )

print("\nAll prompt builder tests passed!")
