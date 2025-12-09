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

import java.util.*;
import java.util.stream.Collectors;

/**
 * 進階 Agentic RAG 範例
 *
 * 進階功能：
 * - 查詢分解（將複雜查詢拆分為子查詢）
 * - 自我反思（評估答案是否足夠）
 * - 迭代檢索（多輪搜尋）
 * - 來源追蹤（引用來源）
 * - 信心評分
 *
 * 這個範例展示了更複雜的代理行為，
 * 包括如何系統性地處理複雜問題。
 */
public class AdvancedAgenticRag {

    private static final Logger log = LoggerFactory.getLogger(AdvancedAgenticRag.class);

    /**
     * 進階助手介面
     *
     * 系統訊息定義了代理的完整思考框架：
     * 分析 → 分解 → 搜尋 → 評估 → 綜合
     */
    @SystemMessage("""
        你是一個具有精密推理能力的進階 AI 研究助手。

        你回答問題的方法：

        1. 分析：首先理解使用者真正在問什麼
           - 識別需要的關鍵資訊
           - 判斷問題是否有多個部分

        2. 分解：對於複雜問題，將其拆分為更簡單的子問題
           - 使用 decomposeQuery 工具分割複雜問題
           - 分別回答每個子問題

        3. 搜尋：使用適當的搜尋策略
           - 從具體搜尋開始
           - 如果結果不足，嘗試更廣泛或替代的詞彙
           - 使用 searchWithRefinement 工具進行迭代搜尋

        4. 評估：評估檢索資訊的品質
           - 檢查是否有足夠資訊來回答
           - 識別資訊中的任何缺口
           - 使用 evaluateInformation 工具評估完整性

        5. 綜合：結合多個來源的資訊
           - 引用你的來源
           - 承認任何限制或不確定性

        總是對你的推理過程保持透明。
        """)
    interface AdvancedAssistant {
        String chat(String userMessage);
    }

    public static void main(String[] args) {
        // 檢查 API Key
        String openAiApiKey = System.getenv("OPENAI_API_KEY");
        if (openAiApiKey == null || openAiApiKey.isEmpty()) {
            log.error("請設定 OPENAI_API_KEY 環境變數");
            return;
        }

        log.info("=== 進階 Agentic RAG 範例 ===\n");

        // ============================================
        // 初始化元件
        // ============================================
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();

        // 索引知識庫
        indexKnowledgeBase(embeddingModel, embeddingStore);

        // ============================================
        // 建立進階工具
        // ============================================
        AdvancedSearchTool searchTool = new AdvancedSearchTool(embeddingModel, embeddingStore);
        QueryDecompositionTool decompositionTool = new QueryDecompositionTool();
        InformationEvaluationTool evaluationTool = new InformationEvaluationTool();

        // ============================================
        // 建立聊天模型
        // ============================================
        // temperature 0.2 讓推理更加精確和一致
        ChatLanguageModel chatModel = OpenAiChatModel.builder()
                .apiKey(openAiApiKey)
                .modelName("gpt-4o-mini")
                .temperature(0.2)
                .build();

        // ============================================
        // 建立進階助手
        // ============================================
        AdvancedAssistant assistant = AiServices.builder(AdvancedAssistant.class)
                .chatLanguageModel(chatModel)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(30))
                .tools(searchTool, decompositionTool, evaluationTool)
                .build();

        log.info("可用的進階工具：");
        log.info("  - AdvancedSearch：多策略文件搜尋");
        log.info("  - QueryDecomposition：將複雜查詢分解為子問題");
        log.info("  - InformationEvaluation：評估答案完整性\n");

        // ============================================
        // 測試複雜查詢
        // ============================================
        String complexQuery = """
            我是新員工，正在考慮工作與生活平衡的選項。
            你能解釋所有彈性工作選項、我能獲得多少休假時間，
            並與工作 5 年後的福利做比較嗎？另外，這些選項
            結合使用有什麼限制？
            """;

        log.info("複雜查詢：");
        log.info(complexQuery);
        log.info("\n" + "=".repeat(70) + "\n");

        String response = assistant.chat(complexQuery);
        log.info("代理回應：\n{}", response);
    }

    /**
     * 進階搜尋工具
     *
     * 功能：
     * - 基本搜尋
     * - 細化搜尋（使用多種策略）
     * - 搜尋歷史追蹤
     */
    static class AdvancedSearchTool {
        private final EmbeddingModel embeddingModel;
        private final EmbeddingStore<TextSegment> embeddingStore;
        private final Map<String, List<String>> searchHistory = new HashMap<>();

        public AdvancedSearchTool(EmbeddingModel embeddingModel, EmbeddingStore<TextSegment> embeddingStore) {
            this.embeddingModel = embeddingModel;
            this.embeddingStore = embeddingStore;
        }

        @Tool("使用特定查詢搜尋文件。返回帶有來源參考的相關文字。")
        public String search(String query) {
            log.info("  [搜尋] 查詢：'{}'", query);

            Embedding queryEmbedding = embeddingModel.embed(query).content();
            List<EmbeddingMatch<TextSegment>> matches = embeddingStore.findRelevant(queryEmbedding, 3, 0.4);

            // 追蹤搜尋歷史
            searchHistory.computeIfAbsent("searches", k -> new ArrayList<>()).add(query);

            if (matches.isEmpty()) {
                return "找不到結果：" + query + "\n請嘗試其他搜尋詞。";
            }

            StringBuilder results = new StringBuilder();
            results.append("找到 ").append(matches.size()).append(" 份相關文件：\n\n");

            for (int i = 0; i < matches.size(); i++) {
                EmbeddingMatch<TextSegment> match = matches.get(i);
                results.append(String.format("[來源 %d - 相關度：%.0f%%]\n%s\n\n",
                        i + 1,
                        match.score() * 100,
                        match.embedded().text().trim()));
            }

            return results.toString();
        }

        @Tool("細化搜尋 - 如果初始結果不佳，會嘗試多種搜尋策略")
        public String searchWithRefinement(String primaryQuery, String alternativeQuery) {
            log.info("  [細化搜尋] 主要：'{}'，備選：'{}'", primaryQuery, alternativeQuery);

            // 主要搜尋
            Embedding primaryEmbedding = embeddingModel.embed(primaryQuery).content();
            List<EmbeddingMatch<TextSegment>> primaryMatches = embeddingStore.findRelevant(primaryEmbedding, 2, 0.5);

            // 備選搜尋
            Embedding altEmbedding = embeddingModel.embed(alternativeQuery).content();
            List<EmbeddingMatch<TextSegment>> altMatches = embeddingStore.findRelevant(altEmbedding, 2, 0.5);

            // 合併並去重
            Set<String> seenTexts = new HashSet<>();
            StringBuilder results = new StringBuilder();
            results.append("合併搜尋結果：\n\n");

            int sourceNum = 1;
            for (EmbeddingMatch<TextSegment> match : primaryMatches) {
                String text = match.embedded().text().trim();
                if (seenTexts.add(text)) {
                    results.append(String.format("[來源 %d - 主要搜尋 - %.0f%%]\n%s\n\n",
                            sourceNum++, match.score() * 100, text));
                }
            }

            for (EmbeddingMatch<TextSegment> match : altMatches) {
                String text = match.embedded().text().trim();
                if (seenTexts.add(text)) {
                    results.append(String.format("[來源 %d - 備選搜尋 - %.0f%%]\n%s\n\n",
                            sourceNum++, match.score() * 100, text));
                }
            }

            if (seenTexts.isEmpty()) {
                return "兩種搜尋策略都找不到結果。請考慮重新組織查詢。";
            }

            return results.toString();
        }

        @Tool("取得搜尋歷史 - 顯示本次對話中已搜尋的內容")
        public String getSearchHistory() {
            List<String> searches = searchHistory.get("searches");
            if (searches == null || searches.isEmpty()) {
                return "尚未執行任何搜尋。";
            }
            return "本次對話的搜尋記錄：\n- " + String.join("\n- ", searches);
        }
    }

    /**
     * 查詢分解工具
     *
     * 將複雜查詢分解為可獨立回答的子問題。
     * 在生產環境中，可以使用 LLM 來進行更智慧的分解。
     */
    static class QueryDecompositionTool {

        @Tool("將複雜查詢分解為可獨立回答的簡單子問題")
        public String decomposeQuery(String complexQuery) {
            log.info("  [分解] 分析中：'{}'", complexQuery.substring(0, Math.min(50, complexQuery.length())) + "...");

            // 簡化的分解邏輯 - 在生產環境中可以使用 LLM
            List<String> subQuestions = new ArrayList<>();

            String lowerQuery = complexQuery.toLowerCase();

            if (lowerQuery.contains("彈性") || lowerQuery.contains("工作") || lowerQuery.contains("flexible")) {
                subQuestions.add("有哪些彈性工作選項？");
            }
            if (lowerQuery.contains("休假") || lowerQuery.contains("假期") || lowerQuery.contains("time off")) {
                subQuestions.add("提供哪些休假福利？");
            }
            if (lowerQuery.contains("比較") || lowerQuery.contains("年後") || lowerQuery.contains("compare")) {
                subQuestions.add("福利如何隨年資變化？");
            }
            if (lowerQuery.contains("限制") || lowerQuery.contains("結合") || lowerQuery.contains("limitation")) {
                subQuestions.add("這些政策有什麼限制或約束？");
            }

            if (subQuestions.isEmpty()) {
                subQuestions.add(complexQuery); // 如果不需要分解，保留原始問題
            }

            return "查詢已分解為 " + subQuestions.size() + " 個子問題：\n" +
                    subQuestions.stream()
                            .map(q -> "  - " + q)
                            .collect(Collectors.joining("\n")) +
                    "\n\n建議：分別搜尋每個子問題以獲得全面覆蓋。";
        }
    }

    /**
     * 資訊評估工具
     *
     * 評估收集的資訊是否足以回答原始問題。
     * 幫助代理決定是否需要更多搜尋。
     */
    static class InformationEvaluationTool {

        @Tool("評估收集的資訊是否足以回答原始問題")
        public String evaluateInformation(String originalQuestion, String gatheredInfo) {
            log.info("  [評估] 評估資訊完整性...");

            // 簡化的評估邏輯
            int infoLength = gatheredInfo.length();
            int questionComplexity = originalQuestion.split("[？?，,。.]").length;

            StringBuilder evaluation = new StringBuilder();
            evaluation.append("資訊評估：\n");

            if (infoLength < 200) {
                evaluation.append("- 覆蓋度：低 - 建議進行額外搜尋\n");
            } else if (infoLength < 500) {
                evaluation.append("- 覆蓋度：中 - 可能需要補充資訊\n");
            } else {
                evaluation.append("- 覆蓋度：高 - 已收集足夠資訊\n");
            }

            evaluation.append("- 問題複雜度：")
                    .append(questionComplexity > 3 ? "高" : "中")
                    .append("\n");

            evaluation.append("- 建議：");
            if (infoLength < 300 && questionComplexity > 2) {
                evaluation.append("執行額外的針對性搜尋");
            } else {
                evaluation.append("可以開始綜合答案");
            }

            return evaluation.toString();
        }
    }

    /**
     * 索引知識庫
     *
     * 建立包含各種政策文件的知識庫。
     */
    private static void indexKnowledgeBase(EmbeddingModel embeddingModel,
                                           EmbeddingStore<TextSegment> embeddingStore) {
        List<Document> documents = List.of(
            // 文件 1：彈性工作政策概述
            Document.from("""
                彈性工作政策 - 概述

                我們提供多種彈性工作安排：

                1. 遠端工作：每週最多 3 天（VP 批准可更多）
                2. 彈性時間：在核心時間（上午 10 點 - 下午 3 點）周圍調整上下班時間
                3. 壓縮工作週：四天每天 10 小時，取代五天每天 8 小時

                核心時間（上午 10 點 - 下午 3 點）適用於所有安排。
                """),

            // 文件 2：彈性工作限制
            Document.from("""
                彈性工作政策 - 限制

                結合彈性工作選項的重要限制：

                - 壓縮工作週僅適用於辦公室工作
                - 未經特別批准，遠端工作和壓縮工作週不能結合使用
                - 最多遠端天數：每週 3 天（標準）或 5 天（VP 批准）
                - 所有安排都需要主管批准
                - 無論何種安排，都必須在核心時間保持可聯繫
                """),

            // 文件 3：新員工休假
            Document.from("""
                休假政策 - 新員工（0-3 年）

                新員工年度休假配置：
                - 年假：15 天
                - 國定假日：10 天（公司規定）
                - 病假：5 天
                - 事假：3 天

                合計：每年 33 天

                遞延：最多可遞延 5 天未使用的年假。
                病假和事假不可遞延。
                """),

            // 文件 4：中級員工休假
            Document.from("""
                休假政策 - 中級員工（3-7 年）

                滿 3 年後的年度休假配置：
                - 年假：20 天（比初始多 5 天）
                - 國定假日：10 天
                - 病假：5 天
                - 事假：3 天

                合計：每年 38 天

                額外福利：遠端工作安排的優先考慮權。
                """),

            // 文件 5：資深員工休假
            Document.from("""
                休假政策 - 資深員工（7 年以上）

                滿 7 年後的年度休假配置：
                - 年假：25 天（比初始多 10 天）
                - 國定假日：10 天
                - 病假：5 天
                - 事假：3 天

                合計：每年 43 天

                額外福利：
                - 滿 10 年後可申請留職停薪假
                - 增強的彈性工作選項
                - 專業發展預算增加
                """),

            // 文件 6：政策比較摘要
            Document.from("""
                政策比較摘要

                按年資的福利進展：

                | 年資        | 年假  | 總休假天數 |
                |------------|-------|-----------|
                | 0-3 年     |  15   |    33     |
                | 3-7 年     |  20   |    38     |
                | 7 年以上    |  25   |    43     |

                從新員工到資深員工的主要差異：
                - 多 10 天年假
                - 彈性安排的優先權
                - 留職停薪假資格
                """)
        );

        // 分割文件
        var splitter = DocumentSplitters.recursive(400, 80);
        List<TextSegment> segments = splitter.splitAll(documents).stream()
                .map(doc -> TextSegment.from(doc.text(), doc.metadata()))
                .toList();

        // 產生嵌入向量並儲存
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
        embeddingStore.addAll(embeddings, segments);

        log.info("已索引 {} 個文件片段\n", segments.size());
    }
}
