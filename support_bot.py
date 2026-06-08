from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize


DATASET_PATH = Path(
    "dataset/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)

REGEX_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE": re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}(?!\w)"
    ),
    "ORDER_NUMBER": re.compile(
        r"\b(?:order|purchase|invoice|ticket|case|tracking)\s*(?:number|no\.?|#|id)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9-]{4,})\b",
        re.IGNORECASE,
    ),
    "ORDER_REFERENCE": re.compile(r"(?<!\w)#([A-Z0-9][A-Z0-9-]{4,})(?!\w)", re.IGNORECASE),
    "MONEY": re.compile(
        r"(?<!\w)(?:USD\s*\d+(?:,\d{3})*(?:\.\d{2})?|\$\s*\d+(?:,\d{3})*(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d{2})?\s?(?:usd|dollars))\b",
        re.IGNORECASE,
    ),
    "DATE": re.compile(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|today|tomorrow|yesterday|next\s+\w+)\b",
        re.IGNORECASE,
    ),
}

SENSITIVE_TERMS: dict[str, tuple[str, ...]] = {
    "legal": (
        "lawyer",
        "lawsuit",
        "legal",
        "attorney",
        "court",
        "subpoena",
        "sue",
        "liability",
    ),
    "medical": (
        "doctor",
        "hospital",
        "medical",
        "medicine",
        "prescription",
        "diagnosis",
        "injury",
        "allergic",
    ),
    "security": (
        "fraud",
        "stolen",
        "identity theft",
        "chargeback",
        "hacked",
        "password leaked",
        "unauthorized charge",
    ),
}

DEFAULT_PLACEHOLDERS: dict[str, str] = {
    "Order Number": "the order number you provided",
    "Account Type": "your account",
    "Online Company Portal Info": "the customer portal",
    "Online Order Interaction": "Orders",
    "Customer Support Hours": "Monday-Friday, 9 AM-6 PM",
    "Customer Support Phone Number": "1-800-555-0199",
    "Website URL": "our website",
    "Refund Amount": "the eligible refund amount",
    "Payment Method": "your original payment method",
    "Shipping Address": "your shipping address",
    "Delivery City": "your delivery city",
    "Delivery Country": "your delivery country",
    "Product Name": "the product",
}


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    category: str


@dataclass(frozen=True)
class RetrievalHit:
    instruction: str
    intent: str
    category: str
    response: str
    score: float


def load_support_data(dataset_path: Path | str = DATASET_PATH) -> pd.DataFrame:
    data = pd.read_csv(dataset_path)
    required = {"instruction", "intent", "category", "response"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {', '.join(sorted(missing))}")

    data = data.dropna(subset=list(required)).copy()
    for column in required:
        data[column] = data[column].astype(str).str.strip()
    data = data[data["instruction"].ne("") & data["intent"].ne("")]
    return data.reset_index(drop=True)


def make_intent_model() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=60000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1200,
                    class_weight="balanced",
                    solver="lbfgs",
                    n_jobs=-1,
                ),
            ),
        ]
    )


class KnowledgeRetriever:
    def __init__(self, n_components: int = 256) -> None:
        self.backend = "faiss"
        self.status = "Not fitted"
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.reducer: TruncatedSVD | None = None
        self.index: Any = None
        self.embeddings: np.ndarray | None = None
        self.rows: list[RetrievalHit] = []

    def fit(self, data: pd.DataFrame) -> "KnowledgeRetriever":
        documents = (
            data["instruction"]
            + " "
            + data["intent"].str.replace("_", " ", regex=False)
            + " "
            + data["category"]
            + " "
            + data["response"]
        ).tolist()
        tfidf = self.vectorizer.fit_transform(documents)
        max_components = max(2, min(tfidf.shape) - 1)
        components = min(self.n_components, max_components)

        if components >= 2:
            self.reducer = TruncatedSVD(n_components=components, random_state=42)
            embeddings = self.reducer.fit_transform(tfidf)
        else:
            embeddings = tfidf.toarray()

        embeddings = normalize(embeddings).astype("float32")
        self.embeddings = embeddings
        self.rows = [
            RetrievalHit(
                instruction=row.instruction,
                intent=row.intent,
                category=row.category,
                response=row.response,
                score=0.0,
            )
            for row in data.itertuples(index=False)
        ]

        self._fit_faiss(embeddings)
        return self

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        if self.embeddings is None:
            raise RuntimeError("KnowledgeRetriever must be fitted before search.")
        query_embedding = self._embed_query(query)
        top_k = max(1, min(top_k, len(self.rows)))

        scores, indices = self.index.search(query_embedding.astype("float32"), top_k)
        return [
            self._with_score(int(idx), float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        ]

    def _fit_faiss(self, embeddings: np.ndarray) -> None:
        try:
            import faiss  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "FAISS is required for vector retrieval. Install faiss-cpu from requirements.txt."
            ) from exc

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self.index = index
        self.status = "FAISS vector search over FAQ embeddings"

    def _embed_query(self, query: str) -> np.ndarray:
        query_tfidf = self.vectorizer.transform([query])
        if self.reducer is not None:
            embedding = self.reducer.transform(query_tfidf)
        else:
            embedding = query_tfidf.toarray()
        return normalize(embedding).astype("float32")

    def _with_score(self, index: int, score: float) -> RetrievalHit:
        row = self.rows[index]
        return RetrievalHit(
            instruction=row.instruction,
            intent=row.intent,
            category=row.category,
            response=row.response,
            score=score,
        )


class SupportBot:
    def __init__(
        self,
        dataset_path: Path | str = DATASET_PATH,
    ) -> None:
        self.data = load_support_data(dataset_path)
        self.intent_model = make_intent_model()
        self.intent_model.fit(self.data["instruction"], self.data["intent"])
        self.intent_to_category = (
            self.data.groupby("intent")["category"].agg(lambda values: values.mode().iat[0]).to_dict()
        )

        self.retriever = KnowledgeRetriever().fit(self.data)

        self.spacy_nlp, self.spacy_status = self._load_spacy()
        self.bert_ner, self.bert_status = self._load_bert()

    @property
    def status(self) -> dict[str, str]:
        return {
            "intent_model": "TF-IDF + Logistic Regression",
            "retrieval": self.retriever.status,
            "spacy": self.spacy_status,
            "bert": self.bert_status,
        }

    def answer(self, message: str, confidence_threshold: float = 0.45, top_k: int = 3) -> dict[str, Any]:
        prediction = self.predict_intent(message)
        entities = self.extract_entities(message)
        escalation_reasons = self.escalation_reasons(message, prediction, confidence_threshold)

        hits = self.retriever.search(f"{message} {prediction.intent}", top_k=top_k)
        selected = self._select_response_hit(hits, prediction.intent)
        response = self._fill_template(selected.response, entities)

        if escalation_reasons:
            response = self._escalation_message(prediction, escalation_reasons)

        return {
            "message": response,
            "prediction": prediction,
            "entities": entities,
            "retrieval_hits": hits,
            "selected_hit": selected,
            "escalate": bool(escalation_reasons),
            "escalation_reasons": escalation_reasons,
        }

    def predict_intent(self, message: str) -> IntentPrediction:
        probabilities = self.intent_model.predict_proba([message])[0]
        best_index = int(np.argmax(probabilities))
        intent = str(self.intent_model.classes_[best_index])
        confidence = float(probabilities[best_index])
        return IntentPrediction(
            intent=intent,
            confidence=confidence,
            category=self.intent_to_category.get(intent, "UNKNOWN"),
        )

    def extract_entities(self, message: str) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []

        for label, pattern in REGEX_PATTERNS.items():
            for match in pattern.finditer(message):
                text = match.group(1) if match.lastindex else match.group(0)
                entities.append(
                    {
                        "source": "regex",
                        "type": "ORDER_NUMBER" if label == "ORDER_REFERENCE" else label,
                        "text": text.strip(),
                        "start": match.start(),
                        "end": match.end(),
                    }
                )

        if self.spacy_nlp is not None:
            for ent in self.spacy_nlp(message).ents:
                entities.append(
                    {
                        "source": "spacy",
                        "type": ent.label_,
                        "text": ent.text,
                        "start": ent.start_char,
                        "end": ent.end_char,
                    }
                )

        if self.bert_ner is not None:
            for ent in self.bert_ner(message):
                label = ent.get("entity_group") or ent.get("entity") or "ENTITY"
                entities.append(
                    {
                        "source": "bert",
                        "type": str(label),
                        "text": str(ent.get("word", "")),
                        "start": ent.get("start"),
                        "end": ent.get("end"),
                        "score": ent.get("score"),
                    }
                )

        return self._dedupe_entities(entities)

    def escalation_reasons(
        self,
        message: str,
        prediction: IntentPrediction,
        confidence_threshold: float,
    ) -> list[str]:
        reasons: list[str] = []
        if prediction.confidence < confidence_threshold:
            reasons.append(f"low intent confidence ({prediction.confidence:.0%})")

        lowered = message.lower()
        for label, terms in SENSITIVE_TERMS.items():
            if any(term in lowered for term in terms):
                reasons.append(f"sensitive {label} issue")

        return reasons

    def _load_spacy(self) -> tuple[Any | None, str]:
        try:
            import spacy  # type: ignore
        except Exception as exc:
            raise RuntimeError("spaCy is required for NER. Install dependencies from requirements.txt.") from exc

        model_name = os.getenv("SUPPORT_BOT_SPACY_MODEL", "en_core_web_sm")
        try:
            return spacy.load(model_name), f"spaCy NER loaded: {model_name}"
        except Exception as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' is required for NER. Run: python -m spacy download {model_name}"
            ) from exc

    def _load_bert(self) -> tuple[Any | None, str]:
        try:
            from transformers import pipeline  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "transformers and torch are required for BERT token classification. "
                "Install dependencies from requirements.txt."
            ) from exc

        model_name = os.getenv("SUPPORT_BOT_BERT_MODEL", "dslim/bert-base-NER")
        try:
            ner = pipeline("token-classification", model=model_name, aggregation_strategy="simple")
            return ner, f"BERT token classifier loaded: {model_name}"
        except Exception as exc:
            raise RuntimeError(
                f"BERT token classification model '{model_name}' is required. "
                "Set SUPPORT_BOT_BERT_MODEL to a local model path if running offline."
            ) from exc

    def _select_response_hit(self, hits: list[RetrievalHit], predicted_intent: str) -> RetrievalHit:
        if not hits:
            return self.retriever.rows[0]
        for hit in hits:
            if hit.intent == predicted_intent:
                return hit
        return hits[0]

    def _fill_template(self, template: str, entities: list[dict[str, Any]]) -> str:
        entity_values = self._entity_placeholders(entities)

        def replace(match: re.Match[str]) -> str:
            key = match.group(1).strip()
            return entity_values.get(key) or DEFAULT_PLACEHOLDERS.get(key) or key.lower()

        return re.sub(r"\{\{\s*([^}]+?)\s*\}\}", replace, template)

    def _entity_placeholders(self, entities: list[dict[str, Any]]) -> dict[str, str]:
        values: dict[str, str] = {}
        for entity in entities:
            entity_type = entity.get("type")
            text = str(entity.get("text", "")).strip()
            if not text:
                continue
            if entity_type == "ORDER_NUMBER":
                values.setdefault("Order Number", text)
            elif entity_type == "EMAIL":
                values.setdefault("Email Address", text)
            elif entity_type == "PHONE":
                values.setdefault("Phone Number", text)
            elif entity_type == "MONEY":
                values.setdefault("Refund Amount", text)
            elif entity_type == "DATE":
                values.setdefault("Date", text)
        return values

    def _escalation_message(self, prediction: IntentPrediction, reasons: list[str]) -> str:
        reason_text = "; ".join(reasons)
        return (
            "I want to route this to a human support specialist so it is handled correctly. "
            f"I classified it as `{prediction.intent}` in `{prediction.category}`, but escalation is recommended because of {reason_text}. "
            "Please share any relevant order or account details you are comfortable providing."
        )

    def _dedupe_entities(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, str, int | None, int | None]] = set()
        unique: list[dict[str, Any]] = []
        for entity in entities:
            key = (
                str(entity.get("type")),
                str(entity.get("text")).lower(),
                entity.get("start"),
                entity.get("end"),
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(entity)
        return unique


def evaluate_pipeline(
    dataset_path: Path | str = DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    confidence_threshold: float = 0.45,
    max_retrieval_rows: int = 1000,
) -> dict[str, Any]:
    data = load_support_data(dataset_path)
    stratify = data["intent"] if data["intent"].value_counts().min() > 1 else None
    train, test = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    model = make_intent_model()
    model.fit(train["instruction"], train["intent"])
    predictions = model.predict(test["instruction"])
    probabilities = model.predict_proba(test["instruction"]).max(axis=1)

    retriever = KnowledgeRetriever().fit(train)
    retrieval_sample = test.sample(
        n=min(max(1, max_retrieval_rows), len(test)),
        random_state=random_state,
    )
    retrieval_hits = [
        retriever.search(row.instruction, top_k=1)[0].intent == row.intent
        for row in retrieval_sample.itertuples(index=False)
    ]

    return {
        "rows": int(len(data)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "intent_accuracy": float(accuracy_score(test["intent"], predictions)),
        "macro_f1": float(f1_score(test["intent"], predictions, average="macro")),
        "weighted_f1": float(f1_score(test["intent"], predictions, average="weighted")),
        "human_escalation_rate": float(np.mean(probabilities < confidence_threshold)),
        "retrieval_intent_at_1": float(np.mean(retrieval_hits)),
        "retrieval_backend": retriever.status,
        "classification_report": classification_report(
            test["intent"],
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }
