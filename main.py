"""
main.py — FastAPI entry point for the Hallucination Detection Module.

Provides REST API endpoints to analyze queries for hallucinations,
extract claims, visualize confidence, and check system health.

Startup events initialize the FAISS index and load ML models.
"""

import logging
import time
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models import (
    QueryRequest,
    HallucinationResponse,
    HealthResponse,
    ClaimVerification,
    VerificationStatus,
    Domain,
)
from app.input_processor import clean_query, detect_domain
from app.llm_client import get_llm_client, BaseLLMClient
from app.claim_extractor import extract_claims
from app.rag import KnowledgeBase
from app.wikipedia_validator import WikipediaValidator
from app.verifier import FactVerifier
from app.self_reflection import self_reflect
from app.scoring import compute_confidence, compute_aggregate_confidence
from app.decision_engine import decide, should_rewrite
from app.response_rewriter import rewrite_response
from app.output_formatter import format_response, generate_confidence_visualization

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Global components (initialized on startup) ────────────────────────────
knowledge_base: KnowledgeBase = None  # type: ignore
fact_verifier: FactVerifier = None  # type: ignore
wiki_validator: WikipediaValidator = None  # type: ignore
llm_client: BaseLLMClient = None  # type: ignore

# Module-level cache for claim verification (claim string -> ClaimVerification)
_VERIFICATION_CACHE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler — initializes models and knowledge base on startup.
    """
    global knowledge_base, fact_verifier, wiki_validator, llm_client

    logger.info("=" * 60)
    logger.info("🚀 Starting Hallucination Detection Module")
    logger.info("=" * 60)

    # Initialize LLM client
    llm_client = get_llm_client()
    logger.info(f"✅ LLM client initialized (provider: {settings.llm_provider})")

    # Initialize knowledge base and FAISS index
    knowledge_base = KnowledgeBase(
        embedding_model_name=settings.embedding_model,
        index_path=settings.faiss_index_path,
        top_k=settings.faiss_top_k,
    )

    # Try to load existing index, otherwise build from sample data
    try:
        knowledge_base.load_documents("data/sample_documents.json")
        if not knowledge_base.load_index():
            logger.info("Building new FAISS index from documents...")
            knowledge_base.build_index()
        logger.info(f"✅ Knowledge base ready ({len(knowledge_base.documents)} documents)")
    except FileNotFoundError:
        logger.warning("⚠️  No sample_documents.json found — RAG will return empty results")
    except Exception as e:
        logger.error(f"⚠️  Knowledge base initialization error: {e}")

    # Initialize fact verifier
    fact_verifier = FactVerifier(
        embedding_model_name=settings.embedding_model,
        nli_model_name=settings.nli_model,
    )
    logger.info("✅ Fact verifier ready")

    # Initialize Wikipedia validator
    wiki_validator = WikipediaValidator()
    logger.info(f"✅ Wikipedia validator ready (enabled: {settings.wikipedia_enabled})")

    logger.info("=" * 60)
    logger.info("🟢 System ready — accepting requests")
    logger.info("=" * 60)

    yield  # Application runs here

    logger.info("Shutting down Hallucination Detection Module")


# ── FastAPI App ────────────────────────────────────────────────────────────

app = FastAPI(
    title="Hallucination Detection Module",
    description=(
        "A production-grade system for detecting hallucinations in AI-generated content. "
        "Combines RAG, NLI, semantic similarity, self-reflection, and Wikipedia validation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ──────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check system health and report loaded model status.
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded=knowledge_base is not None and fact_verifier is not None,
        knowledge_base_size=len(knowledge_base.documents) if knowledge_base else 0,
    )


@app.post("/analyze", response_model=HallucinationResponse, tags=["Analysis"])
async def analyze_query(request: QueryRequest):
    """
    Full hallucination detection pipeline.

    Takes a user query, generates an LLM response, extracts claims,
    verifies them, scores confidence, and returns a structured verdict.
    """
    try:
        start_time = time.perf_counter()
        
        # ── Step 1: Process Input ──
        cleaned_query = clean_query(request.query)
        domain = detect_domain(cleaned_query, request.domain)
        logger.info(f"📝 Query: '{cleaned_query[:80]}...' | Domain: {domain.value}")

        # ── Step 2: Generate LLM Response ──
        llm_response = await llm_client.generate(cleaned_query)
        logger.info(f"🤖 LLM response generated ({len(llm_response)} chars)")

        # ── Step 3: Extract Claims ──
        claims = await extract_claims(llm_client, llm_response)
        logger.info(f"📋 Extracted {len(claims)} claims")

        if not claims:
            # If no claims extracted, return the response as-is with neutral status
            return format_response(
                query=cleaned_query,
                domain=domain,
                original_answer=llm_response,
                final_answer=llm_response,
                claim_verifications=[],
                aggregate_confidence=0.5,
                overall_status=VerificationStatus.UNCERTAIN,
                all_sources=[],
            )

        # ── Step 4: Self-Reflection ──
        reflection = await self_reflect(llm_client, cleaned_query, llm_response)
        logger.info(f"🪞 Self-reflection score: {reflection.reflection_score:.2f}")

        # ── Step 5: Verify Each Claim (in parallel) ──
        async def process_claim(claim: str) -> ClaimVerification:
            if claim in _VERIFICATION_CACHE:
                logger.info(f"⚡ Cache hit for claim: {claim[:40]}...")
                return _VERIFICATION_CACHE[claim]

            # Retrieve evidence from RAG
            rag_results = await knowledge_base.retrieve_async(claim) if knowledge_base and knowledge_base.index else []

            # Retrieve evidence from Wikipedia
            wiki_evidence = None
            if wiki_validator and settings.wikipedia_enabled:
                try:
                    wiki_evidence = await wiki_validator.validate_claim(claim)
                except Exception as e:
                    logger.warning(f"Wikipedia validation failed for claim: {e}")

            # Run fact verification
            verification = await fact_verifier.verify_claim_async(claim, rag_results, wiki_evidence)

            # Compute confidence score
            confidence = compute_confidence(
                similarity_score=verification["similarity_score"],
                nli_label=verification["nli_label"],
                nli_confidence=verification["nli_confidence"],
                source_reliability=verification["source_reliability"],
                self_reflection_score=reflection.reflection_score,
            )

            # Determine status
            status = decide(confidence)

            # Build claim verification result
            cv = ClaimVerification(
                claim=claim,
                similarity_score=verification["similarity_score"],
                nli_label=verification["nli_label"],
                nli_confidence=verification["nli_confidence"],
                source_reliability=verification["source_reliability"],
                confidence=confidence,
                status=status,
                supporting_evidence=verification["supporting_evidence"],
                sources=verification["sources"],
            )
            # Add to cache (bound by memory, simple implementation)
            if len(_VERIFICATION_CACHE) > 5000:
                _VERIFICATION_CACHE.clear()  # very basic eviction
            _VERIFICATION_CACHE[claim] = cv
            return cv

        logger.info("⚡ Running parallel claim verification...")
        claim_verifications = await asyncio.gather(*(process_claim(c) for c in claims))
        all_sources: list[str] = []
        for cv in claim_verifications:
            all_sources.extend(cv.sources)
        all_sources = list(set(all_sources))

        # ── Step 6: Aggregate Scoring ──
        claim_confidences = [cv.confidence for cv in claim_verifications]
        aggregate_confidence = compute_aggregate_confidence(claim_confidences)
        overall_status = decide(aggregate_confidence)
        logger.info(f"📊 Aggregate confidence: {aggregate_confidence:.3f} → {overall_status.value}")

        # ── Step 7: Rewrite if Hallucinated ──
        final_answer = llm_response
        was_rewritten = False

        if should_rewrite(overall_status):
            logger.info("🔄 Rewriting response using verified sources...")
            # Collect all evidence from verified/uncertain claims
            verified_evidence = []
            for cv in claim_verifications:
                if cv.status != VerificationStatus.HALLUCINATED:
                    verified_evidence.extend(cv.supporting_evidence)

            final_answer = await rewrite_response(
                llm_client, cleaned_query, verified_evidence
            )
            was_rewritten = True
            logger.info("✅ Response rewritten")

        # ── Step 8: Format Output ──
        formatted_response = format_response(
            query=cleaned_query,
            domain=domain,
            original_answer=llm_response,
            final_answer=final_answer,
            claim_verifications=claim_verifications,
            aggregate_confidence=aggregate_confidence,
            overall_status=overall_status,
            all_sources=all_sources,
            self_reflection=reflection,
            was_rewritten=was_rewritten,
        )
        
        end_time = time.perf_counter()
        logger.info(f"⏱️ Total processing time: {end_time - start_time:.2f} seconds")
        
        return formatted_response

    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/claims", tags=["Analysis"])
async def extract_claims_endpoint(request: QueryRequest):
    """
    Extract atomic factual claims from a query's LLM response.

    Useful for debugging or when you only need claim decomposition
    without full verification.
    """
    try:
        cleaned_query = clean_query(request.query)
        llm_response = await llm_client.generate(cleaned_query)
        claims = await extract_claims(llm_client, llm_response)

        return {
            "query": cleaned_query,
            "llm_response": llm_response,
            "claims": claims,
            "claim_count": len(claims),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/visualize", tags=["Analysis"])
async def visualize_confidence(request: QueryRequest):
    """
    Run the full pipeline and return confidence visualization data.

    Returns per-claim breakdown with color coding, bar percentages,
    and a confidence distribution histogram for dashboard rendering.
    """
    # Run the full analyze pipeline
    result = await analyze_query(request)

    # Generate visualization data
    viz_data = generate_confidence_visualization(result.claim_details)

    return {
        "query": result.query,
        "overall_confidence": result.confidence,
        "overall_status": result.status.value,
        "visualization": viz_data,
    }


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level="info",
    )
