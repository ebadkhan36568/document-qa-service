import ingest
from tabulate import tabulate
files = [
    "data/1706.03762v7.pdf",
    "data/1810.04805v2.pdf",
    "data/2005.11401v4.pdf",
    "data/2106.09685v2.pdf",
    "data/2201.11903v6.pdf",
    "data/2210.03629v3.pdf",
    "data/2302.13971v1.pdf",
    "data/2305.10601v2.pdf",
    "data/2307.09288v2.pdf",
    "data/2312.10997v5.pdf",
]
questions_20 = [
    # Attention Is All You Need
    {
        "question": "What is the dimensionality (d_k) of the key and query vectors in the Transformer base model?",
        "source": "data/1706.03762v7.pdf",
        "page": 3,
    },
    {
        "question": "How many attention heads (h) are used in the multi-head attention layers of the Transformer base model?",
        "source": "data/1706.03762v7.pdf",
        "page": 3,
    },

    # Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
    {
        "question": "What are the two main RAG formulations introduced in the paper?",
        "source": "data/2005.11401v4.pdf",
        "page": 2,
    },
    {
        "question": "Which neural retriever is used as the default dense retrieval model for knowledge-intensive NLP tasks?",
        "source": "data/2005.11401v4.pdf",
        "page": 4,
    },

    # BERT
    {
        "question": "How many trainable parameters does the BERT_LARGE model contain in total?",
        "source": "data/1810.04805v2.pdf",
        "page": 6,
    },
    {
        "question": "Which two special classification tokens are used in BERT's input representation format?",
        "source": "data/1810.04805v2.pdf",
        "page": 3,
    },

    # LoRA
    {
        "question": "What equation describes the forward pass in LoRA, where the input h is modified using the low-rank matrices A and B?",
        "source": "data/2106.09685v2.pdf",
        "page": 3,
    },
    {
        "question": "According to the LoRA ablation study, how should matrix A be initialized before training?",
        "source": "data/2106.09685v2.pdf",
        "page": 4,
    },

    # Chain-of-Thought Prompting
    {
        "question": "On which multi-step mathematical word-problem benchmark did PaLM 540B with Chain-of-Thought prompting outperform the previous state-of-the-art?",
        "source": "data/2201.11903v6.pdf",
        "page": 3,
    },
    {
        "question": "What type of few-shot examples are provided in prompts to elicit Chain-of-Thought reasoning?",
        "source": "data/2201.11903v6.pdf",
        "page": 2,
    },

    # ReAct
    {
        "question": "What are the three components of a standard ReAct reasoning and action trajectory?",
        "source": "data/2210.03629v3.pdf",
        "page": 2,
    },
    {
        "question": "On which task category did ReAct achieve the greatest improvement over standard baseline prompting in reducing hallucinations?",
        "source": "data/2210.03629v3.pdf",
        "page": 6,
    },

    # LLaMA
    {
        "question": "How many training tokens were used to pre-train the original LLaMA model family?",
        "source": "data/2302.13971v1.pdf",
        "page": 2,
    },
    {
        "question": "Which optimizer was used during LLaMA pre-training, and what learning-rate schedule parameters were specified?",
        "source": "data/2302.13971v1.pdf",
        "page": 4,
    },

    # Tree of Thoughts
    {
        "question": "Which two algorithmic search strategies are evaluated in the Tree of Thoughts framework?",
        "source": "data/2305.10601v2.pdf",
        "page": 2,
    },
    {
        "question": "What success rate did Tree of Thoughts achieve on the Game of 24 task, compared with the 7.3% success rate of standard Chain-of-Thought prompting?",
        "source": "data/2305.10601v2.pdf",
        "page": 5,
    },

    # LLaMA 2
    {
        "question": "What is the maximum context window length supported by the LLaMA 2 models?",
        "source": "data/2307.09288v2.pdf",
        "page": 3,
    },
    {
        "question": "How many total pre-training tokens were used for LLaMA 2, and how does this compare with the original LLaMA?",
        "source": "data/2307.09288v2.pdf",
        "page": 2,
    },

    # Retrieval-Augmented Generation Survey
    {
        "question": "What are the three main paradigms used to categorize the evolution of Retrieval-Augmented Generation (RAG)?",
        "source": "data/2312.10997v5.pdf",
        "page": 2,
    },
    {
        "question": "What is the difference between pre-retrieval and post-retrieval processing in an advanced RAG pipeline?",
        "source": "data/2312.10997v5.pdf",
        "page": 5,
    },
]
chunk_sizes_with_overlap=[(300, 55), (600, 105), (1000, 175)]
def find_hit_rate(files: list[str], questions: list[str], chunk_sizes_with_overlap: list[tuple[int]])->None:
    headers=["Retrieval_method"]
    semantic_rate=["Semantic_rate"]
    keyword_rate=["Keyword_rate"]
    hybrid_rate=["Hybrid_rate"]
    for chunk_size, overlap in chunk_sizes_with_overlap:
        ingest.store_data(files, chunk_size, overlap)
        headers.append(chunk_size)
        semantic_hits=0
        keyword_hits=0
        hybrid_hits=0
        for question in questions:
            _,_,_,semantic_metas=ingest.semantic_search(question["question"], 3)
            _,_,_,keyword_metas=ingest.keyword_search(question["question"], 3)
            _,_,_,hybrid_metas=ingest.hybrid_search(question["question"], 3)
            if any(meta.get("source")==question["source"] and meta.get("page")==question["page"] for meta in semantic_metas):
                semantic_hits+=1
            if any(meta.get("source")==question["source"] and meta.get("page")==question["page"] for meta in keyword_metas):
                keyword_hits+=1
            if any(meta.get("source")==question["source"] and meta.get("page")==question["page"] for meta in hybrid_metas):
                hybrid_hits+=1
        semantic_rate.append(semantic_hits*100/len(questions))
        keyword_rate.append(keyword_hits*100/len(questions))
        hybrid_rate.append(hybrid_hits*100/len(questions))
    data=[semantic_rate, keyword_rate, hybrid_rate]
    print(tabulate(data, headers=headers, tablefmt="grid"))
if __name__=="__main__":
    find_hit_rate(files, questions_20, chunk_sizes_with_overlap)