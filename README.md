# RAG 與 Agentic RAG 實作範例

本專案使用 **LangChain4j** 框架，展示傳統 RAG（檢索增強生成）與 Agentic RAG（代理式檢索增強生成）的差異與實作方式。

---

## 目錄

1. [什麼是 RAG？](#什麼是-rag)
2. [傳統 RAG vs Agentic RAG](#傳統-rag-vs-agentic-rag)
3. [專案結構](#專案結構)
4. [環境設定](#環境設定)
5. [傳統 RAG 範例說明](#傳統-rag-範例說明)
6. [Agentic RAG 範例說明](#agentic-rag-範例說明)
7. [進階 Agentic RAG 範例說明](#進階-agentic-rag-範例說明)
8. [執行方式](#執行方式)
9. [核心概念解析](#核心概念解析)

---

## 什麼是 RAG？

**RAG（Retrieval-Augmented Generation，檢索增強生成）** 是一種結合資訊檢索與大型語言模型（LLM）的技術架構。

### 為什麼需要 RAG？

大型語言模型有以下限制：
- **知識截止日期**：模型訓練後的新資訊無法得知
- **幻覺問題**：可能產生看似合理但錯誤的答案
- **私有資料**：無法存取企業內部文件或專有知識

RAG 透過在生成答案前，先從外部知識庫檢索相關資訊，解決上述問題。

### RAG 基本流程

```
使用者問題 → 向量化 → 相似度搜尋 → 取得相關文件 → 結合提示 → LLM 生成答案
```

---

## 傳統 RAG vs Agentic RAG

### 傳統 RAG

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   使用者    │ ──→ │   檢索器    │ ──→ │    LLM     │ ──→ 答案
│    問題     │     │  (單次)     │     │   生成     │
└─────────────┘     └─────────────┘     └─────────────┘
```

**特點：**
- 線性、單向流程
- 固定的檢索策略
- 無法判斷檢索結果是否足夠
- 無法處理複雜的多步驟問題

### Agentic RAG

```
┌─────────────┐     ┌─────────────────────────────────────┐
│   使用者    │ ──→ │              AI Agent               │
│    問題     │     │  ┌─────────┐  ┌─────────┐          │
└─────────────┘     │  │  推理   │→ │ 工具選擇 │          │
                    │  └─────────┘  └─────────┘          │
                    │       ↓            ↓               │
                    │  ┌─────────────────────────┐       │
                    │  │   工具箱               │       │
                    │  │  • 文件搜尋            │       │
                    │  │  • 網路搜尋            │       │
                    │  │  • 計算器              │       │
                    │  │  • 資料庫查詢          │       │
                    │  └─────────────────────────┘       │
                    │       ↓                            │
                    │  ┌─────────┐  ┌─────────┐          │
                    │  │結果評估 │→ │ 迭代/完成│ ──→ 答案 │
                    │  └─────────┘  └─────────┘          │
                    └─────────────────────────────────────┘
```

**特點：**
- 具有自主推理能力
- 可使用多種工具
- 能夠迭代優化檢索策略
- 可分解複雜問題
- 保持對話記憶

### 比較表

| 特性 | 傳統 RAG | Agentic RAG |
|------|----------|-------------|
| 流程類型 | 線性、單次 | 迭代、多輪 |
| 檢索策略 | 固定 | 動態調整 |
| 工具使用 | 僅向量搜尋 | 多種工具 |
| 複雜問題處理 | 有限 | 可分解處理 |
| 結果評估 | 無 | 自我評估 |
| 對話記憶 | 無 | 有 |
| 實作複雜度 | 低 | 高 |
| 延遲時間 | 低 | 較高 |
| 成本 | 低 | 較高 |

---

## 專案結構

```
ai-rag/
├── pom.xml                                    # Maven 專案配置
├── README.md                                  # 本說明文件
└── src/main/
    ├── java/org/example/rag/
    │   ├── traditional/
    │   │   └── TraditionalRagExample.java     # 傳統 RAG 範例
    │   └── agentic/
    │       ├── AgenticRagExample.java         # Agentic RAG 範例
    │       └── AdvancedAgenticRag.java        # 進階 Agentic RAG
    └── resources/
        ├── logback.xml                        # 日誌配置
        └── documents/
            └── sample_document.txt            # 範例文件
```

---

## 環境設定

### 系統需求

- **Java 17** 或更高版本
- **Maven 3.6** 或更高版本
- **OpenAI API Key**

### 安裝步驟

1. **確認 Java 版本**
   ```bash
   java -version
   # 應顯示 17 或更高版本
   ```

2. **設定環境變數**

   Windows (PowerShell):
   ```powershell
   $env:OPENAI_API_KEY="your-api-key-here"
   ```

   Windows (CMD):
   ```cmd
   set OPENAI_API_KEY=your-api-key-here
   ```

   Linux/macOS:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

3. **下載依賴**
   ```bash
   mvn clean compile
   ```

---

## 傳統 RAG 範例說明

**檔案位置：** `src/main/java/org/example/rag/traditional/TraditionalRagExample.java`

### 程式碼架構

```java
// 1. 建立嵌入模型（本地執行，不需 API）
EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

// 2. 建立向量儲存庫
EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();

// 3. 載入並分割文件
DocumentSplitter splitter = DocumentSplitters.recursive(300, 50);
List<TextSegment> segments = splitter.splitAll(documents);

// 4. 產生嵌入向量並儲存
List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
embeddingStore.addAll(embeddings, segments);

// 5. 建立內容檢索器
ContentRetriever contentRetriever = EmbeddingStoreContentRetriever.builder()
    .embeddingStore(embeddingStore)
    .embeddingModel(embeddingModel)
    .maxResults(3)        // 最多返回 3 個結果
    .minScore(0.5)        // 最低相似度門檻
    .build();

// 6. 建立 AI 助手
Assistant assistant = AiServices.builder(Assistant.class)
    .chatLanguageModel(chatModel)
    .contentRetriever(contentRetriever)
    .build();

// 7. 查詢
String answer = assistant.chat("公司的遠端工作政策是什麼？");
```

### 執行流程

1. **文件準備**：載入 HR 政策文件（遠端工作、休假、工時等）
2. **文件分割**：將長文件切分成 300 字元的片段，重疊 50 字元
3. **向量化**：使用 AllMiniLmL6V2 模型將文字轉為向量
4. **建立索引**：將向量存入記憶體向量庫
5. **查詢處理**：
   - 將使用者問題轉為向量
   - 在向量庫中搜尋最相似的文件片段
   - 將檢索到的內容與問題一起送給 LLM
   - LLM 根據檢索內容生成答案

### 限制

- 無法判斷檢索結果是否相關或足夠
- 對於需要多步推理的問題效果不佳
- 無法結合多個來源的資訊
- 沒有記憶功能，每次查詢獨立

---

## Agentic RAG 範例說明

**檔案位置：** `src/main/java/org/example/rag/agentic/AgenticRagExample.java`

### 核心概念：工具（Tools）

Agentic RAG 的關鍵是讓 AI 代理可以使用多種工具：

```java
// 文件搜尋工具
static class DocumentSearchTool {
    @Tool("搜尋公司 HR 文件，使用特定關鍵字可獲得更好結果")
    public String searchDocuments(String query) {
        // 執行向量搜尋
        Embedding queryEmbedding = embeddingModel.embed(query).content();
        List<EmbeddingMatch<TextSegment>> matches =
            embeddingStore.findRelevant(queryEmbedding, 3, 0.5);
        // 返回搜尋結果
        return formatResults(matches);
    }
}

// 計算工具
static class CalculatorTool {
    @Tool("計算數字總和，輸入以逗號分隔的數字")
    public String sum(String numbers) {
        // 執行加總計算
        double result = Arrays.stream(numbers.split(","))
            .mapToDouble(Double::parseDouble)
            .sum();
        return "總和：" + result;
    }
}

// 政策比較工具
static class PolicyComparisonTool {
    @Tool("比較兩個政策或主題")
    public String comparePolicies(String topic1, String topic2) {
        // 分別搜尋兩個主題並比較
        // ...
    }
}
```

### 系統提示（System Message）

```java
@SystemMessage("""
    你是一個具有公司文件和工具存取權限的智慧 HR 助手。

    重要：你應該在回答每個問題前進行推理：
    1. 首先，分析需要什麼資訊來回答問題
    2. 使用適當的工具搜尋相關資訊
    3. 如果第一次搜尋不足，嘗試不同的搜尋詞
    4. 對於複雜問題，將其分解為更簡單的子問題
    5. 如果找不到資訊，清楚說明你搜尋了什麼

    總是向使用者解釋你的推理過程。
    """)
interface AgenticAssistant {
    String chat(String userMessage);
}
```

### 建立代理

```java
AgenticAssistant assistant = AiServices.builder(AgenticAssistant.class)
    .chatLanguageModel(chatModel)
    .chatMemory(MessageWindowChatMemory.withMaxMessages(20))  // 記憶最近 20 則訊息
    .tools(documentSearchTool, calculatorTool, policyComparisonTool)
    .build();
```

### 執行流程範例

**使用者問題：** "如果我已經工作 4 年，每年總共有多少天假期，包括年假、假日、病假和個人假？"

**代理推理過程：**

1. **分析問題**：需要找到 3-7 年年資員工的各種假期天數
2. **選擇工具**：使用 DocumentSearchTool 搜尋 "vacation policy 3-7 years"
3. **執行搜尋**：找到相關文件片段
4. **評估結果**：資訊足夠，包含所有假期類型
5. **計算**：使用 CalculatorTool 計算 20 + 10 + 5 + 3 = 38
6. **生成答案**：結合資訊生成完整回答

---

## 進階 Agentic RAG 範例說明

**檔案位置：** `src/main/java/org/example/rag/agentic/AdvancedAgenticRag.java`

### 進階功能

#### 1. 查詢分解（Query Decomposition）

將複雜問題分解為多個子問題：

```java
@Tool("將複雜查詢分解為可獨立回答的子問題")
public String decomposeQuery(String complexQuery) {
    List<String> subQuestions = new ArrayList<>();

    String lowerQuery = complexQuery.toLowerCase();

    if (lowerQuery.contains("彈性") || lowerQuery.contains("工作")) {
        subQuestions.add("有哪些彈性工作選項？");
    }
    if (lowerQuery.contains("假期") || lowerQuery.contains("休假")) {
        subQuestions.add("提供哪些休假福利？");
    }
    if (lowerQuery.contains("比較") || lowerQuery.contains("年後")) {
        subQuestions.add("福利如何隨年資變化？");
    }

    return "查詢已分解為 " + subQuestions.size() + " 個子問題：\n" +
           String.join("\n", subQuestions);
}
```

#### 2. 迭代搜尋（Iterative Search）

使用多種搜尋策略：

```java
@Tool("使用細化策略搜尋 - 如果初始結果不佳會嘗試多種搜尋策略")
public String searchWithRefinement(String primaryQuery, String alternativeQuery) {
    // 主要搜尋
    List<EmbeddingMatch<TextSegment>> primaryMatches =
        embeddingStore.findRelevant(primaryEmbedding, 2, 0.5);

    // 備選搜尋
    List<EmbeddingMatch<TextSegment>> altMatches =
        embeddingStore.findRelevant(altEmbedding, 2, 0.5);

    // 合併並去重結果
    return combineResults(primaryMatches, altMatches);
}
```

#### 3. 資訊評估（Information Evaluation）

評估收集的資訊是否足夠：

```java
@Tool("評估收集的資訊是否足以回答原始問題")
public String evaluateInformation(String originalQuestion, String gatheredInfo) {
    StringBuilder evaluation = new StringBuilder();
    evaluation.append("資訊評估：\n");

    if (gatheredInfo.length() < 200) {
        evaluation.append("- 覆蓋度：低 - 建議進行額外搜尋\n");
    } else if (gatheredInfo.length() < 500) {
        evaluation.append("- 覆蓋度：中 - 可能需要補充資訊\n");
    } else {
        evaluation.append("- 覆蓋度：高 - 已收集足夠資訊\n");
    }

    return evaluation.toString();
}
```

#### 4. 搜尋歷史追蹤

```java
@Tool("取得搜尋歷史 - 顯示本次對話中已執行的搜尋")
public String getSearchHistory() {
    List<String> searches = searchHistory.get("searches");
    if (searches == null || searches.isEmpty()) {
        return "尚未執行任何搜尋。";
    }
    return "本次對話的搜尋記錄：\n- " + String.join("\n- ", searches);
}
```

---

## 執行方式

### 編譯專案

```bash
cd D:/projects/ai-rag
mvn clean compile
```

### 執行傳統 RAG

```bash
mvn exec:java -Dexec.mainClass="org.example.rag.traditional.TraditionalRagExample"
```

### 執行 Agentic RAG

```bash
mvn exec:java -Dexec.mainClass="org.example.rag.agentic.AgenticRagExample"
```

### 執行進階 Agentic RAG

```bash
mvn exec:java -Dexec.mainClass="org.example.rag.agentic.AdvancedAgenticRag"
```

---

## 核心概念解析

### 嵌入（Embedding）

嵌入是將文字轉換為數值向量的過程，使電腦能夠理解語義相似性。

```java
// 使用本地模型產生嵌入（不需要 API）
EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

// 將文字轉為向量
Embedding embedding = embeddingModel.embed("公司的休假政策").content();
// 結果：[0.023, -0.156, 0.089, ...] （384 維向量）
```

### 向量儲存庫（Vector Store）

儲存嵌入向量並支援相似度搜尋：

```java
// 記憶體內向量庫（適合開發測試）
EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();

// 儲存向量
store.add(embedding, textSegment);

// 相似度搜尋
List<EmbeddingMatch<TextSegment>> matches = store.findRelevant(
    queryEmbedding,
    3,      // 返回前 3 個結果
    0.5     // 最低相似度分數
);
```

### 文件分割（Document Splitting）

將長文件分割成適合處理的片段：

```java
// 遞迴分割器：300 字元片段，50 字元重疊
DocumentSplitter splitter = DocumentSplitters.recursive(300, 50);

// 分割文件
List<TextSegment> segments = splitter.splitAll(documents);
```

**為什麼需要重疊？**
- 避免重要資訊被切斷在片段邊界
- 保持上下文連續性

### AI Services

LangChain4j 的高階抽象，簡化 AI 應用開發：

```java
// 定義介面
interface Assistant {
    String chat(String message);
}

// 建立實作
Assistant assistant = AiServices.builder(Assistant.class)
    .chatLanguageModel(model)
    .contentRetriever(retriever)  // 加入 RAG
    .tools(tool1, tool2)          // 加入工具
    .chatMemory(memory)           // 加入記憶
    .build();

// 使用
String answer = assistant.chat("你的問題");
```

---

## 使用的依賴說明

| 依賴 | 用途 |
|------|------|
| `langchain4j` | 核心框架 |
| `langchain4j-open-ai` | OpenAI API 整合 |
| `langchain4j-embeddings-all-minilm-l6-v2` | 本地嵌入模型 |
| `langchain4j-document-parser-apache-tika` | 文件解析（PDF、Word 等） |
| `langchain4j-web-search-engine-tavily` | 網路搜尋（可選） |

---

## 延伸學習

### 生產環境建議

1. **向量資料庫**：使用 Chroma、Pinecone、Milvus 等專業向量資料庫
2. **嵌入模型**：考慮使用 OpenAI Embeddings 或其他更強大的模型
3. **快取**：實作查詢快取減少 API 呼叫
4. **監控**：加入日誌和指標追蹤
5. **安全性**：妥善管理 API 金鑰

### 相關資源

- [LangChain4j 官方文件](https://docs.langchain4j.dev/)
- [OpenAI API 文件](https://platform.openai.com/docs/)
- [RAG 論文](https://arxiv.org/abs/2005.11401)

---

## 授權

本專案僅供學習參考使用。
