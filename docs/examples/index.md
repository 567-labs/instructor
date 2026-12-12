---
title: Instructor Cookbook Collection
description: Practical examples and recipes for solving real-world problems with structured outputs
---

# Instructor Cookbooks

<div class="grid cards" markdown>

- :material-text-box-multiple: **Text Processing**

    Extract structured information from text documents

    [:octicons-arrow-right-16: View Recipes](#text-processing)

- :material-image: **Multi-Modal**

    Work with images and other media types

    [:octicons-arrow-right-16: View Recipes](#multi-modal-examples)

- :material-database: **Data Tools**

    Integrate with databases and data processing tools

    [:octicons-arrow-right-16: View Recipes](#data-tools)

- :material-server: **Deployment**

    Options for local and cloud deployment

    [:octicons-arrow-right-16: View Recipes](#deployment-options)

</div>

Choose a task below. Install the [extra for your provider](../installation.md)
and set its credentials. Most recipes choose the provider and model once
with [`from_provider`](../concepts/from_provider.md). Recipes that trace
or configure an existing SDK client use its matching wrapper.

## Text Processing

### Classification Examples

| Example | Description | Use Case |
|---------|-------------|----------|
| [Single Classification](single_classification.md) | Basic classification with a single category | Content categorization |
| [Multiple Classification](multiple_classification.md) | Handling multiple classification categories | Multi-label document tagging |
| [Choosing classification types](classification.md) | Choose a response type for your labels | Standardized taxonomies |
| [Bulk classification](bulk_classification.md) | Select tag IDs for related inputs | Grouped inputs |
| [Concurrent classification with LangSmith](batch_classification_langsmith.md) | Trace individual async calls | Performance monitoring |
| [Local Classification](local_classification.md) | Classification without external APIs | Offline processing |

### Information Extraction

| Example | Description | Use Case |
|---------|-------------|----------|
| [Entity Resolution](entity_resolution.md) | Validate references and draw a dependency graph | Contract review |
| [Contact Information](extract_contact_info.md) | Extract structured contact details | CRM data entry |
| [PII scrubbing](pii.md) | Replace exact matches for personal information | Redaction review |
| [Citation Extraction](exact_citations.md) | Match supporting quotes against source text | Research |
| [Patient-reported medication use](medication_adherence.md) | Extract quoted statements from a synthetic call | Pharmacist review |
| [Action Items](action_items.md) | Extract tasks from text | Meeting follow-ups |
| [Search Query Processing](search.md) | Structure complex search queries | Search enhancement |

### Document Processing

| Example | Description | Use Case |
|---------|-------------|----------|
| [Document Segmentation](document_segmentation.md) | Divide documents into meaningful sections | Long-form content analysis |
| [Planning and Tasks](planning-tasks.md) | Break down complex queries into subtasks | Project management |
| [Knowledge Graph Generation](knowledge_graph.md) | Create relationship graphs from text | Information visualization |
| [Knowledge Graph Building](../examples/building_knowledge_graphs.md) | Build and query knowledge graphs | Semantic data modeling |
| [Chain of Density](../tutorials/6-chain-of-density.ipynb) | Implement iterative summarization | Entity coverage |

## Multi-Modal Examples

### Vision Processing

| Example | Description | Use Case |
|---------|-------------|----------|
| [Table Extraction](tables_from_vision.md) | Convert image tables to structured data | Data entry automation |
| [Table Extraction with GPT-6 Luna](extracting_tables.md) | Advanced table extraction | Complex table processing |
| [Receipt Information](extracting_receipts.md) | Extract data from receipt images | Expense management |
| [Slide Content Extraction](extract_slides.md) | Convert slides to structured text | Presentation analysis |
| [Image to Ad Copy](image_to_ad_copy.md) | Generate ad text from images | Marketing automation |
| [YouTube Clip Analysis](youtube_clips.md) | Extract info from video clips | Content moderation |

### Multi-Modal Processing

| Example | Description | Use Case |
|---------|-------------|----------|
| [Audio with Gemini](multi_modal_gemini.md) | Send audio inline or reuse a file | Transcription and summaries |

## Data Tools

### Database Integration

| Example | Description | Use Case |
|---------|-------------|----------|
| [SQLModel Integration](sqlmodel.md) | Store AI-generated data in SQL databases | Persistent storage |
| [Pandas DataFrame](pandas_df.md) | Work with structured data in Pandas | Data analysis |

### Streaming and Processing

| Example | Description | Use Case |
|---------|-------------|----------|
| [Partial Response Streaming](partial_streaming.md) | Stream partial results in real-time | Interactive applications |
| [Self-Critique and Correction](self_critique.md) | Implement self-assessment | Quality improvement |

### API Integration

| Example | Description | Use Case |
|---------|-------------|----------|
| [Content Moderation](moderation.md) | Implement content filtering | Trust & safety |
| [Source-grounded claims and product facts](product_fact_provenance.md) | Validate extracted evidence against its source | Extraction and review |
| [Question generation with OpenAI Batch](batch_job_oai.md) | Match each answer to its source by ID | Retrieval evaluation |
| [Few-Shot Learning](examples.md) | Use contextual examples in prompts | Performance tuning |
| [Persistent memory with Dakera](persistent_memory_dakera.md) | Recall scoped statements and store confirmed quotes | Stateful applications |

### Observability & Tracing

| Example | Description | Use Case |
|---------|-------------|----------|
| [Langfuse Tracing](tracing_with_langfuse.md) | Open-source LLM engineering | Observability & Debugging
| [Arize tracing](tracing_with_arize.md) | Local Phoenix or Arize AX | Model timing and token usage |

## Deployment Options

### Model Providers

| Example | Description | Use Case |
|---------|-------------|----------|
| [Groq Cloud API](groq.md) | High-performance inference | Low-latency applications |
| [Mistral](mistral.md) | Mistral SDK | Tool calling |
| [IBM watsonx.ai](watsonx.md) | Route through LiteLLM | IBM project models |

### Local Deployment

| Example | Description | Use Case |
|---------|-------------|----------|
| [Ollama Integration](ollama.md) | Local open-source models | Privacy-focused applications |

## Stay Updated

Subscribe to our newsletter for updates on new features and usage tips:

<iframe src="https://embeds.beehiiv.com/2faf420d-8480-4b6e-8d6f-9c5a105f917a?slim=true" data-test-id="beehiiv-embed" height="52" frameborder="0" scrolling="no" style="margin: 0; border-radius: 0px !important; background-color: transparent;"></iframe>

Looking for more structured learning? Check out our [Tutorial series](../tutorials/index.md) for step-by-step guides.
