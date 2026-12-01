## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT:
To develop an intelligent multidocument retrieval system that can access multiple research papers, retrieve relevant information based on user queries, and generate meaningful responses using a Large Language Model (LLM).


### DESIGN STEPS:


#### STEP 1:
Import the required libraries, configure the OpenAI API key, and initialize the asynchronous execution environment using nest_asyncio.

#### STEP 2:
Load three research papers and create vector search tools and summary tools for each document using LlamaIndex. Combine all the generated tools into a single list for multidocument retrieval.

#### STEP 3:
Configure the GPT-4o-mini language model and text embedding model. Create a FunctionAgent using the collected document tools and submit a query about chatbot testing and evaluation results to retrieve and generate relevant information.


### PROGRAM:
```python
from pathlib import Path
import nest_asyncio
import llama_index.llms.openai.utils as openai_utils
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.agent import FunctionCallingAgentWorker, AgentRunner

from helper import get_openai_api_key
from utils import get_doc_tools

# Setup
OPENAI_API_KEY = get_openai_api_key()
nest_asyncio.apply()

openai_utils.ALL_AVAILABLE_MODELS["gpt-4o-mini"] = 128000
openai_utils.CHAT_MODELS["gpt-4o-mini"] = 128000

Settings.llm = OpenAI(model="gpt-4o-mini")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002")

# 1. Setup an agent over 3 papers
urls = [
    "https://openreview.net/pdf?id=HuK8Kk6ZZ3",
    "https://openreview.net/pdf?id=DUk0KZdJxB",
    "https://openreview.net/pdf?id=dKPpCMdUtL",
]

papers = [
    "bias.pdf",
    "child.pdf",
    "ML.pdf",
]

paper_to_tools_dict = {}
for paper in papers:
    print(f"Getting tools for paper: {paper}")
    vector_tool, summary_tool = get_doc_tools(paper, Path(paper).stem)
    paper_to_tools_dict[paper] = [vector_tool, summary_tool]

initial_tools = [t for paper in papers for t in paper_to_tools_dict[paper]]
print(len(initial_tools))

llm = OpenAI(model="gpt-4o-mini")

agent_worker = FunctionCallingAgentWorker.from_tools(
    initial_tools,
    llm=llm,
    verbose=True,
)
agent = AgentRunner(agent_worker)

# Query the agent
response = agent.query(
    "Tell me about the dataset used in Intervention Bias as Disparate Impact, "
    "and then tell me about the evaluation results"
)
print(str(response))

response = agent.query("Give me a summary of Intervention Bias as Disparate Impact")
print(str(response))

```



### OUTPUT:

<img width="1865" height="708" alt="Screenshot 2026-11-30 100542" src="https://github.com/user-attachments/assets/9d2f2b4b-e325-4c06-949f-4adc2bddb759" />

<img width="1852" height="516" alt="Screenshot 2026-11-30 100642" src="https://github.com/user-attachments/assets/5bbe6c3c-f937-4cf9-91ec-dae4c24d696e" />


### RESULT:
Thus, the multidocument retrieval agent was successfully designed and implemented using LlamaIndex. The agent retrieved relevant information from the loaded research papers and generated meaningful responses to user queries using GPT-4o-mini.

