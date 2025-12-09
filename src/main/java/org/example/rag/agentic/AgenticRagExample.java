package org.example.rag.agentic;

import dev.langchain4j.agent.tool.Tool;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.service.SystemMessage;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;
import java.util.stream.Collectors;

/**
 * Agentic RAG（代理式檢索增強生成）範例
 *
 * 與傳統 RAG 的主要差異：
 * 1. 代理可以「推理」是否有足夠資訊
 * 2. 代理可以使用「多種工具」（文件搜尋、計算等）
 * 3. 代理可以「迭代」並優化搜尋策略
 * 4. 代理可以「分解」複雜查詢為子查詢
 * 5. 代理維持跨互動的「記憶」
 *
 * 流程：
 * 查詢 → 代理推理 → 工具選擇 → 執行工具
 *      → 評估結果 → (需要時循環) → 生成答案
 *
 * 這展示了 AI Agent 如何自主決策來解決複雜問題。
 */
public class AgenticRagExample {

    private static final Logger log = LoggerFactory.getLogger(AgenticRagExample.class);

    /**
     * 代理式助手介面
     *
     * @SystemMessage 定義代理的行為指引：
     * - 如何分析問題
     * - 如何使用工具
     * - 如何處理資訊不足的情況
     */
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

    public static void main(String[] args) {
        // 檢查 API Key
        String openAiApiKey = System.getenv("OPENAI_API_KEY");
        if (openAiApiKey == null || openAiApiKey.isEmpty()) {
            log.error("請設定 OPENAI_API_KEY 環境變數");
            return;
        }

        log.info("=== Agentic RAG 範例 ===");
        log.info("展示具有推理和工具使用能力的代理式 RAG\n");

        // ============================================
        // 初始化元件
        // ============================================
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();

        // 載入並索引文件
        log.info("[設定] 索引文件中...");
        indexDocuments(embeddingModel, embeddingStore);

        // ============================================
        // 建立工具
        // ============================================
        // 代理可以使用這些工具來完成任務
        DocumentSearchTool documentSearchTool = new DocumentSearchTool(embeddingModel, embeddingStore);
        CalculatorTool calculatorTool = new CalculatorTool();
        PolicyComparisonTool policyComparisonTool = new PolicyComparisonTool(embeddingModel, embeddingStore);

        // ============================================
        // 建立聊天模型
        // ============================================
        // temperature 0.3 讓推理更精確
        ChatLanguageModel chatModel = OpenAiChatModel.builder()
                .apiKey(openAiApiKey)
                .modelName("gpt-4o-mini")
                .temperature(0.3)
                .build();

        // ============================================
        // 建立代理式助手
        // ============================================
        // 結合：聊天模型 + 對話記憶 + 工具
        AgenticAssistant assistant = AiServices.builder(AgenticAssistant.class)
                .chatLanguageModel(chatModel)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(20))  // 記住最近 20 則訊息
                .tools(documentSearchTool, calculatorTool, policyComparisonTool)
                .build();

        log.info("[設定] 代理式助手已就緒，可用工具：\n");
        log.info("  - DocumentSearchTool：搜尋公司文件");
        log.info("  - CalculatorTool：執行數學計算");
        log.info("  - PolicyComparisonTool：比較不同政策\n");

        // ============================================
        // 展示代理行為 - 複雜查詢
        // ============================================
        String[] complexQueries = {
            // 查詢 1：需要多次搜尋
            "如果我已經工作 4 年，每年總共有多少天假期？包括年假、假日、病假和事假。",

            // 查詢 2：需要對矛盾資訊進行推理
            "我可以完全在家工作並使用壓縮工作週嗎？",

            // 查詢 3：需要分解為子查詢
            "比較新員工和資深員工的年假政策，並計算天數差異"
        };

        for (int i = 0; i < complexQueries.length; i++) {
            log.info("=".repeat(60));
            log.info("查詢 {}：{}", i + 1, complexQueries[i]);
            log.info("=".repeat(60));

            String response = assistant.chat(complexQueries[i]);
            log.info("\n代理回應：\n{}\n", response);
        }

        // ============================================
        // 展示記憶功能 - 後續問題
        // ============================================
        log.info("=".repeat(60));
        log.info("後續查詢（使用記憶）：那些未使用的假期可以遞延嗎？");
        log.info("=".repeat(60));
        String followUp = assistant.chat("那些未使用的假期可以遞延嗎？");
        log.info("\n代理回應：\n{}\n", followUp);

        // ============================================
        // 總結
        // ============================================
        log.info("=== Agentic RAG 範例完成 ===");
        log.info("\n觀察重點：");
        log.info("1. 代理會「推理」需要什麼資訊");
        log.info("2. 代理使用「多種工具」收集資訊");
        log.info("3. 代理在需要時會「計算」結果");
        log.info("4. 代理「記住」先前查詢的上下文");
    }

    /**
     * 文件搜尋工具
     *
     * 允許代理搜尋公司的 HR 文件。
     * @Tool 註解讓 LangChain4j 知道這是一個可用的工具，
     * 並提供描述讓 LLM 知道何時該使用它。
     */
    static class DocumentSearchTool {
        private final EmbeddingModel embeddingModel;
        private final EmbeddingStore<TextSegment> embeddingStore;

        public DocumentSearchTool(EmbeddingModel embeddingModel, EmbeddingStore<TextSegment> embeddingStore) {
            this.embeddingModel = embeddingModel;
            this.embeddingStore = embeddingStore;
        }

        @Tool("搜尋公司 HR 文件以獲取資訊。使用具體關鍵字可獲得更好結果。")
        public String searchDocuments(String query) {
            log.info("  [工具] 文件搜尋：'{}'", query);

            // 將查詢轉為向量
            Embedding queryEmbedding = embeddingModel.embed(query).content();

            // 執行相似度搜尋
            List<EmbeddingMatch<TextSegment>> matches = embeddingStore.findRelevant(queryEmbedding, 3, 0.5);

            if (matches.isEmpty()) {
                return "找不到相關文件：" + query;
            }

            // 格式化結果
            String results = matches.stream()
                    .map(match -> String.format("[相關度：%.2f] %s",
                            match.score(),
                            match.embedded().text()))
                    .collect(Collectors.joining("\n\n---\n\n"));

            log.info("  [工具] 找到 {} 份相關文件", matches.size());
            return results;
        }
    }

    /**
     * 計算工具
     *
     * 允許代理執行數學計算。
     * 當需要加總假期天數或計算差異時會用到。
     */
    static class CalculatorTool {

        @Tool("計算數字總和。輸入應為逗號分隔的數字。")
        public String sum(String numbers) {
            log.info("  [工具] 計算總和：{}", numbers);
            try {
                double result = 0;
                for (String num : numbers.split(",")) {
                    result += Double.parseDouble(num.trim());
                }
                return String.format("總和：%.0f", result);
            } catch (NumberFormatException e) {
                return "錯誤：提供的數字無效";
            }
        }

        @Tool("計算兩個數字的差異。")
        public String difference(String a, String b) {
            log.info("  [工具] 計算差異：{} - {}", a, b);
            try {
                double numA = Double.parseDouble(a.trim());
                double numB = Double.parseDouble(b.trim());
                return String.format("差異：%.0f", numA - numB);
            } catch (NumberFormatException e) {
                return "錯誤：提供的數字無效";
            }
        }
    }

    /**
     * 政策比較工具
     *
     * 允許代理比較兩個不同的政策或主題。
     * 會分別搜尋兩個主題並將結果並列呈現。
     */
    static class PolicyComparisonTool {
        private final EmbeddingModel embeddingModel;
        private final EmbeddingStore<TextSegment> embeddingStore;

        public PolicyComparisonTool(EmbeddingModel embeddingModel, EmbeddingStore<TextSegment> embeddingStore) {
            this.embeddingModel = embeddingModel;
            this.embeddingStore = embeddingStore;
        }

        @Tool("比較公司文件中的兩個政策或主題。提供兩個要比較的主題。")
        public String comparePolicies(String topic1, String topic2) {
            log.info("  [工具] 政策比較：'{}' vs '{}'", topic1, topic2);

            // 分別搜尋兩個主題
            Embedding embedding1 = embeddingModel.embed(topic1).content();
            Embedding embedding2 = embeddingModel.embed(topic2).content();

            List<EmbeddingMatch<TextSegment>> matches1 = embeddingStore.findRelevant(embedding1, 2, 0.5);
            List<EmbeddingMatch<TextSegment>> matches2 = embeddingStore.findRelevant(embedding2, 2, 0.5);

            // 格式化比較結果
            StringBuilder comparison = new StringBuilder();
            comparison.append("=== ").append(topic1).append(" ===\n");
            matches1.forEach(m -> comparison.append(m.embedded().text()).append("\n"));
            comparison.append("\n=== ").append(topic2).append(" ===\n");
            matches2.forEach(m -> comparison.append(m.embedded().text()).append("\n"));

            return comparison.toString();
        }
    }

    /**
     * 索引文件到向量庫
     *
     * 建立知識庫，包含各種 HR 政策文件。
     */
    private static void indexDocuments(EmbeddingModel embeddingModel,
                                       EmbeddingStore<TextSegment> embeddingStore) {
        List<Document> documents = List.of(
            // 文件 1：遠端工作政策
            Document.from("""
                遠端工作政策

                本公司支援彈性遠端工作安排。員工經主管批准後，
                每週最多可遠端工作 3 天。全職遠端工作需要副總級別
                批准，並根據職位需求和績效歷史來決定。

                遠端工作者必須在核心時間（上午 10 點至下午 3 點）
                保持可聯繫狀態，並參加所有必要的團隊會議。
                需要可靠的網路連線和適當的居家辦公設備。

                注意：壓縮工作週必須在辦公室執行，除非獲得
                部門主管的特別批准。
                """),

            // 文件 2：休假政策
            Document.from("""
                休假與請假政策

                全職員工享有以下帶薪休假：
                - 年資 0-3 年：每年 15 天年假
                - 年資 3-7 年：每年 20 天年假
                - 年資 7 年以上：每年 25 天年假

                此外，所有員工還享有：
                - 每年 10 天國定假日
                - 每年 5 天病假
                - 每年 3 天事假

                未使用的年假最多可遞延 5 天。
                病假和事假不可遞延。
                """),

            // 文件 3：工作時間政策
            Document.from("""
                工作時間與彈性安排

                標準工作時間為週一至週五，上午 9 點至下午 6 點。
                但我們提供彈性排程選項：

                核心時間：所有員工必須在上午 10 點至下午 3 點
                保持可聯繫狀態，以便協作和開會。

                彈性時間：在核心時間之外，員工可經主管批准調整
                上下班時間。早起的人可以早上 7 點開始工作，
                夜貓子可以工作到晚上 8 點。

                壓縮工作週：經批准，員工可以選擇每週工作四天，
                每天 10 小時，取代五天每天 8 小時的安排。
                此選項僅適用於辦公室工作。
                """),

            // 文件 4：新員工入職
            Document.from("""
                新員工入職福利

                新員工（年資 0-3 年）的基本假期配置：
                - 15 天年假
                - 10 天國定假日
                - 5 天病假
                - 3 天事假
                合計：每年 33 天假期

                滿 3 年後，員工額外獲得 5 天年假。
                滿 7 年後，員工再額外獲得 5 天年假。
                """),

            // 文件 5：資深員工福利
            Document.from("""
                資深員工福利

                年資 7 年以上的員工被視為資深員工，享有：
                - 25 天年假（比新員工多 10 天）
                - 遠端工作優先權
                - 額外專業發展預算
                - 指導計畫資格

                資深員工在滿 10 年後可能有資格申請留職停薪假。
                """)
        );

        // 分割文件
        var splitter = DocumentSplitters.recursive(500, 100);
        List<TextSegment> segments = splitter.splitAll(documents).stream()
                .map(doc -> TextSegment.from(doc.text(), doc.metadata()))
                .toList();

        // 產生嵌入向量並儲存
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
        embeddingStore.addAll(embeddings, segments);

        log.info("[設定] 已索引 {} 個文件片段", segments.size());
    }
}
