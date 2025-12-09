package org.example.rag.traditional;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

/**
 * 傳統 RAG（檢索增強生成）範例
 *
 * 流程：
 * 1. 載入文件
 * 2. 分割成片段
 * 3. 產生嵌入向量
 * 4. 儲存至向量資料庫
 * 5. 查詢 → 檢索 → 生成
 *
 * 這是一個線性、單次的方法，沒有推理或迭代機制。
 *
 * 特點：
 * - 簡單直接的流程
 * - 適合簡單的問答場景
 * - 無法處理複雜的多步驟問題
 * - 無法判斷檢索結果是否足夠
 */
public class TraditionalRagExample {

    private static final Logger log = LoggerFactory.getLogger(TraditionalRagExample.class);

    /**
     * AI 服務介面 - 定義與 LLM 互動的方法
     * LangChain4j 會自動實作這個介面
     */
    interface Assistant {
        String chat(String userMessage);
    }

    public static void main(String[] args) {
        // 檢查 API Key
        String openAiApiKey = System.getenv("OPENAI_API_KEY");
        if (openAiApiKey == null || openAiApiKey.isEmpty()) {
            log.error("請設定 OPENAI_API_KEY 環境變數");
            return;
        }

        log.info("=== 傳統 RAG 範例 ===");
        log.info("展示簡單的線性 RAG 流程\n");

        // ============================================
        // 步驟 1：建立嵌入模型
        // ============================================
        // 使用本地的 AllMiniLmL6V2 模型，不需要 API
        // 此模型將文字轉換為 384 維的向量
        log.info("[步驟 1] 建立嵌入模型...");
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // ============================================
        // 步驟 2：建立向量儲存庫
        // ============================================
        // 使用記憶體內儲存，適合開發測試
        // 生產環境建議使用 Chroma、Pinecone 等專業向量資料庫
        log.info("[步驟 2] 建立向量儲存庫...");
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();

        // ============================================
        // 步驟 3：載入範例文件
        // ============================================
        // 模擬載入 HR 知識庫文件
        log.info("[步驟 3] 載入並處理文件...");
        List<Document> documents = createSampleDocuments();

        // ============================================
        // 步驟 4：分割文件
        // ============================================
        // recursive(300, 50) 表示：
        // - 每個片段最多 300 字元
        // - 片段之間重疊 50 字元（保持上下文連續性）
        log.info("[步驟 4] 分割文件...");
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 50);
        List<TextSegment> segments = splitter.splitAll(documents).stream()
                .map(doc -> TextSegment.from(doc.text(), doc.metadata()))
                .toList();
        log.info("建立了 {} 個文字片段", segments.size());

        // ============================================
        // 步驟 5：產生嵌入向量並儲存
        // ============================================
        // 將每個文字片段轉換為向量並存入向量庫
        log.info("[步驟 5] 產生嵌入向量並儲存...");
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
        embeddingStore.addAll(embeddings, segments);
        log.info("已儲存 {} 個嵌入向量", embeddings.size());

        // ============================================
        // 步驟 6：建立聊天模型
        // ============================================
        // 使用 OpenAI 的 gpt-4o-mini 模型
        // temperature 0.7 提供適度的創意性
        log.info("[步驟 6] 建立聊天模型...");
        ChatLanguageModel chatModel = OpenAiChatModel.builder()
                .apiKey(openAiApiKey)
                .modelName("gpt-4o-mini")
                .temperature(0.7)
                .build();

        // ============================================
        // 步驟 7：建立內容檢索器
        // ============================================
        // 配置檢索參數：
        // - maxResults(3)：最多返回 3 個相關片段
        // - minScore(0.5)：相似度至少 50% 才會返回
        log.info("[步驟 7] 建立內容檢索器...");
        ContentRetriever contentRetriever = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(3)
                .minScore(0.5)
                .build();

        // ============================================
        // 步驟 8：建立 AI 助手
        // ============================================
        // 結合聊天模型與內容檢索器
        // LangChain4j 會自動：
        // 1. 將使用者問題轉為向量
        // 2. 搜尋相關文件
        // 3. 將文件內容加入提示
        // 4. 呼叫 LLM 生成答案
        log.info("[步驟 8] 建立 RAG AI 助手...");
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatLanguageModel(chatModel)
                .contentRetriever(contentRetriever)
                .build();

        // ============================================
        // 步驟 9：查詢系統
        // ============================================
        log.info("\n[步驟 9] 查詢 RAG 系統...\n");

        // 準備測試問題
        String[] questions = {
            "公司的遠端工作政策是什麼？",
            "員工有多少天年假？",
            "核心工作時間是幾點到幾點？"
        };

        // 執行查詢
        for (String question : questions) {
            log.info("問題：{}", question);
            String answer = assistant.chat(question);
            log.info("答案：{}\n", answer);
            log.info("-".repeat(50));
        }

        // ============================================
        // 總結
        // ============================================
        log.info("\n=== 傳統 RAG 範例完成 ===");
        log.info("觀察重點：");
        log.info("1. 每次查詢都遵循「檢索→生成」的固定流程");
        log.info("2. 系統不會判斷檢索結果是否足夠");
        log.info("3. 無法處理需要多步推理的複雜問題");
        log.info("4. 每次查詢獨立，沒有對話記憶");
    }

    /**
     * 建立範例文件（模擬 HR 知識庫）
     *
     * 在實際應用中，這些文件會從檔案系統、
     * 資料庫或其他來源載入。
     */
    private static List<Document> createSampleDocuments() {
        return List.of(
            // 文件 1：遠端工作政策
            Document.from("""
                遠端工作政策

                本公司支援彈性遠端工作安排。員工經主管批准後，
                每週最多可遠端工作 3 天。全職遠端工作需要副總級別
                批准，並根據職位需求和績效歷史來決定。

                遠端工作者必須在核心時間（上午 10 點至下午 3 點）
                保持可聯繫狀態，並參加所有必要的團隊會議。
                需要可靠的網路連線和適當的居家辦公設備。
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

                未使用的年假最多可遞延 5 天至下一年。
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
                """),

            // 文件 4：績效考核流程
            Document.from("""
                績效考核流程

                績效考核每年進行兩次，分別在 6 月和 12 月。
                考核流程包括：

                1. 員工自評
                2. 主管評估與回饋
                3. 360 度同儕回饋（選擇性）
                4. 下一期目標設定

                績效評等會影響年度獎金和薪資調整。
                晉升通常在 12 月的考核週期中考慮。
                """)
        );
    }
}
