
from core.citation_normalizer import CitationNormalizer


print("Initializing Citation Normalizer Tests...")

normalizer = CitationNormalizer()


# Test 1: Grouped citations

answer = "Project details [Source 2, Source 3]."

result = normalizer.normalize(answer)

assert result == (
    "Project details [Source 2] [Source 3]."
)

print("\nGROUPED CITATION TEST PASSED")


# Test 2: Multiple source references

answer = "[Source 1, Source 2, Source 3]"

result = normalizer.normalize(answer)

assert result == "[Source 1] [Source 2] [Source 3]"

print("\nMULTIPLE SOURCE TEST PASSED")


# Test 3: Short grouped format

answer = "[Source 1, 2, 3]"

result = normalizer.normalize(answer)

assert result == "[Source 1] [Source 2] [Source 3]"

print("\nSHORT GROUPED FORMAT TEST PASSED")


# Test 4: Valid citations remain unchanged

answer = "Project details [Source 1]."

assert normalizer.normalize(answer) == answer

print("\nVALID CITATION PRESERVATION TEST PASSED")


# Test 5: Multiple citation groups

answer = (
    "Project A [Source 1, Source 2]. "
    "Project B [Source 3, Source 4]."
)

result = normalizer.normalize(answer)

assert result == (
    "Project A [Source 1] [Source 2]. "
    "Project B [Source 3] [Source 4]."
)

print("\nMULTIPLE GROUPS TEST PASSED")


# Test 6: Invalid source IDs are preserved
# for rejection by the citation validator

answer = "[Source 1, Source 99]"

result = normalizer.normalize(answer)

assert result == "[Source 1] [Source 99]"

print("\nINVALID SOURCE PRESERVATION TEST PASSED")


# Test 7: Empty answer

assert normalizer.normalize("") == ""

print("\nEMPTY ANSWER TEST PASSED")


# Test 8: Abstention preservation

answer = (
    "The provided documents do not contain "
    "sufficient information to answer this question."
)

assert normalizer.normalize(answer) == answer

print("\nABSTENTION PRESERVATION TEST PASSED")


# Test 9: Malformed citation preservation

answer = "[Source abc, Source 2]"

assert normalizer.normalize(answer) == answer

print("\nMALFORMED CITATION PRESERVATION TEST PASSED")


# Test 10: Idempotency

answer = "[Source 1, Source 2]"

result = normalizer.normalize(answer)

assert normalizer.normalize(result) == result

print("\nIDEMPOTENCY TEST PASSED")


print("\nAll citation normalizer tests passed!")
