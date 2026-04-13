import json
import re

class GlossaryRetriever:
    def __init__(self, dict_path="d:/NLP Project/Codes/v4_ran_transformer/slang_dict.json"):
        with open(dict_path, 'r') as f:
            self.slang_dict = json.load(f)
            
    def retrieve_context(self, sentence):
        """
        Scans a noisy sentence and injects any found dictionary definitions as a context prompt.
        """
        words = re.findall(r'\b\w+\b', sentence.lower())
        found_mappings = []
        for w in words:
            if w in self.slang_dict:
                found_mappings.append(f"{w} = {self.slang_dict[w]}")
        
        # Deduplicate
        found_mappings = list(set(found_mappings))
        
        if len(found_mappings) == 0:
            return f"Normalize: {sentence}"
        
        context_str = ", ".join(found_mappings)
        return f"[Context: {context_str}] Normalize: {sentence}"

if __name__ == "__main__":
    retriever = GlossaryRetriever()
    print(retriever.retrieve_context("omg u r so kewl and gr8"))
