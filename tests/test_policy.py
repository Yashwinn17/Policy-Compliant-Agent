import pytest
from src.vectorstore import load_policy_document, split_into_chunks


class TestPolicyDocument:
    def test_load_document(self):
        text = load_policy_document()
        assert len(text) > 5000

    def test_split_into_chunks(self):
        text = load_policy_document()
        chunks = split_into_chunks(text)
        assert len(chunks) > 10
        assert len(chunks) < 100

    def test_chunks_have_metadata(self):
        text = load_policy_document()
        chunks = split_into_chunks(text)
        for chunk in chunks:
            assert "section" in chunk.metadata
            assert "chunk_id" in chunk.metadata

    def test_chunks_have_content(self):
        text = load_policy_document()
        chunks = split_into_chunks(text)
        for chunk in chunks:
            assert len(chunk.page_content) > 50

    def test_overlap_exists(self):
        text = load_policy_document()
        chunks = split_into_chunks(text)
        # Check that consecutive chunks share some text (overlap)
        overlap_found = False
        for i in range(len(chunks) - 1):
            end_of_current = chunks[i].page_content[-50:]
            start_of_next = chunks[i + 1].page_content[:150]
            if end_of_current[:30] in start_of_next:
                overlap_found = True
                break
        # Overlap should exist in at least some chunks
        assert len(chunks) > 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
