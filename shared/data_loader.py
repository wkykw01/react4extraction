"""
DocRED Dataset Loader

This module provides utilities for loading and processing the DocRED dataset
for document-level relation extraction tasks.

Dataset Structure:
    - vertexSet: List of entity mentions grouped by entity
    - labels: List of relation annotations (h, t, r, evidence)
    - sents: List of sentences in the document
    - title: Document title
"""

import json
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Entity:
    """Entity mention in a document"""
    name: str
    type: str  # PER, ORG, LOC, TIME, NUM, MISC
    pos: Tuple[int, int]  # Token position (start, end)
    sent_id: int  # Sentence ID


@dataclass
class Relation:
    """Relation annotation"""
    head: int  # Index in vertexSet
    tail: int  # Index in vertexSet
    relation: str  # Relation type (e.g., P17, P131)
    evidence: List[int]  # List of sentence IDs as evidence


@dataclass
class Document:
    """DocRED document"""
    title: str
    sents: List[List[str]]  # List of sentences (each sentence is a list of tokens)
    vertexSet: List[List[Entity]]  # List of entity groups
    labels: List[Relation]  # Ground truth relations

    def get_text(self) -> str:
        """Get the full document text"""
        return " ".join([" ".join(sent) for sent in self.sents])

    def get_entity_name(self, entity_idx: int) -> str:
        """Get the name of an entity by its index"""
        if 0 <= entity_idx < len(self.vertexSet):
            return self.vertexSet[entity_idx][0].name
        return ""

    def get_entity_type(self, entity_idx: int) -> str:
        """Get the type of an entity by its index"""
        if 0 <= entity_idx < len(self.vertexSet):
            return self.vertexSet[entity_idx][0].type
        return ""

    def format_for_display(self) -> str:
        """Format document for display"""
        text = f"Title: {self.title}\n\n"
        text += "Document:\n"
        for i, sent in enumerate(self.sents):
            text += f"[{i}] {' '.join(sent)}\n"

        text += "\nEntities:\n"
        for i, entity_group in enumerate(self.vertexSet):
            entity = entity_group[0]
            text += f"[{i}] {entity.name} ({entity.type})\n"

        if self.labels:
            text += "\nRelations:\n"
            for rel in self.labels:
                head_name = self.get_entity_name(rel.head)
                tail_name = self.get_entity_name(rel.tail)
                text += f"{head_name} --[{rel.relation}]--> {tail_name} (evidence: {rel.evidence})\n"

        return text


class DocREDLoader:
    """Loader for DocRED dataset"""

    def __init__(self, data_dir: str = "data"):
        """
        Initialize the data loader

        Args:
            data_dir: Directory containing DocRED JSON files
        """
        self.data_dir = data_dir
        self.rel_info = self._load_relation_info()

    def _load_relation_info(self) -> Dict[str, str]:
        """Load relation type descriptions"""
        rel_info_path = os.path.join(self.data_dir, "rel_info.json")
        if os.path.exists(rel_info_path):
            with open(rel_info_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def get_relation_description(self, rel_id: str) -> str:
        """Get human-readable description of a relation type"""
        return self.rel_info.get(rel_id, rel_id)

    def load_dataset(self, split: str = "dev", max_samples: Optional[int] = None) -> List[Document]:
        """
        Load DocRED dataset

        Args:
            split: Dataset split ('train', 'dev', or 'test')
            max_samples: Maximum number of samples to load (None = load all)

        Returns:
            List of Document objects
        """
        if split == "train":
            filename = "train_annotated.json"
        elif split == "dev":
            filename = "dev.json"
        elif split == "test":
            filename = "test.json"
        else:
            raise ValueError(f"Unknown split: {split}. Use 'train', 'dev', or 'test'")

        filepath = os.path.join(self.data_dir, filename)

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        print(f"Loading {split} dataset from {filepath}...")

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if max_samples is not None:
            data = data[:max_samples]

        documents = []
        for item in data:
            # Parse entities
            vertexSet = []
            for entity_group in item.get("vertexSet", []):
                entities = []
                for mention in entity_group:
                    entity = Entity(
                        name=mention["name"],
                        type=mention["type"],
                        pos=(mention["pos"][0], mention["pos"][1]),
                        sent_id=mention["sent_id"]
                    )
                    entities.append(entity)
                vertexSet.append(entities)

            # Parse relations
            labels = []
            for label in item.get("labels", []):
                relation = Relation(
                    head=label["h"],
                    tail=label["t"],
                    relation=label["r"],
                    evidence=label.get("evidence", [])
                )
                labels.append(relation)

            # Create document
            doc = Document(
                title=item.get("title", ""),
                sents=item.get("sents", []),
                vertexSet=vertexSet,
                labels=labels
            )
            documents.append(doc)

        print(f"Loaded {len(documents)} documents from {split} split")
        return documents

    def get_sample_document(self, split: str = "dev", index: int = 0) -> Optional[Document]:
        """Get a single sample document"""
        docs = self.load_dataset(split=split, max_samples=index + 1)
        if index < len(docs):
            return docs[index]
        return None


# Example usage
if __name__ == "__main__":
    loader = DocREDLoader()

    # Load a sample from dev set
    print("=" * 80)
    print("Loading a sample document from dev set...")
    print("=" * 80)

    doc = loader.get_sample_document(split="dev", index=0)

    if doc:
        print(doc.format_for_display())
        print("\n" + "=" * 80)
        print(f"Relation descriptions:")
        print("=" * 80)
        for rel in doc.labels[:5]:  # Show first 5 relations
            print(f"{rel.relation}: {loader.get_relation_description(rel.relation)}")
