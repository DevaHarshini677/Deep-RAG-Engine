
from core.llm import GeminiLLM


print("Initializing Gemini LLM...")

llm = GeminiLLM()

print("Model:", llm.get_model_name())

# Test basic answer generation

prompt = """
Explain Retrieval-Augmented Generation
in two simple sentences.
"""

response = llm.generate(prompt)

assert isinstance(response, str)
assert len(response.strip()) > 0

print("\nANSWER GENERATION TEST PASSED")

print("\nGenerated Answer:")
print(response)


# Test empty prompt handling

try:

    llm.generate("")

except ValueError:

    print("\nEMPTY PROMPT TEST PASSED")

else:

    raise AssertionError(
        "Empty prompt should raise ValueError"
    )


print("\nAll LLM tests passed!")
