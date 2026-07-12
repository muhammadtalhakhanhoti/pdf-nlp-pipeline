const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, AlignmentType, ImageRun, PageBreak, TableOfContents, ShadingType,
  VerticalAlign,
} = require("docx");
const fs = require("fs");
const path = require("path");

const FIG = (name) => path.join(__dirname, "..", "figures", name);
const PAGE_WIDTH_DXA = 12240; // Letter
const MARGIN = 1440;

function img(name, widthPx, heightPx) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 200, after: 100 },
    children: [
      new ImageRun({
        type: "png",
        data: fs.readFileSync(FIG(name)),
        transformation: { width: widthPx, height: heightPx },
      }),
    ],
  });
}

function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 300 },
    children: [new TextRun({ text, italics: true, size: 20, color: "555555" })],
  });
}

function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 400, after: 200 }, children: [new TextRun(text)] });
}
function h2(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 300, after: 150 }, children: [new TextRun(text)] });
}
function p(text, opts = {}) {
  return new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text, ...opts })] });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } });
}

function cell(text, opts = {}) {
  return new TableCell({
    width: opts.width || { size: 2000, type: WidthType.DXA },
    shading: opts.header ? { type: ShadingType.CLEAR, fill: "2E5395" } : undefined,
    verticalAlign: VerticalAlign.CENTER,
    margins: { top: 80, bottom: 80, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: String(text), bold: !!opts.header, color: opts.header ? "FFFFFF" : "000000", size: 20 })],
    })],
  });
}

function resultsTable() {
  const header = new TableRow({
    tableHeader: true,
    children: ["Model", "N-gram", "Accuracy", "Precision", "Recall", "F1-score"].map((t) => cell(t, { header: true, width: { size: 1500, type: WidthType.DXA } })),
  });
  const rows = [
    ["Naive Bayes", "Unigram", "1.00", "1.00", "1.00", "1.00"],
    ["Logistic Regression", "Unigram", "1.00", "1.00", "1.00", "1.00"],
    ["Naive Bayes", "Bigram", "1.00", "1.00", "1.00", "1.00"],
    ["Logistic Regression", "Bigram", "1.00", "1.00", "1.00", "1.00"],
    ["Naive Bayes", "Trigram", "1.00", "1.00", "1.00", "1.00"],
    ["Logistic Regression", "Trigram", "1.00", "1.00", "1.00", "1.00"],
  ].map((r) => new TableRow({ children: r.map((t) => cell(t, { width: { size: 1500, type: WidthType.DXA } })) }));
  return new Table({
    width: { size: 9000, type: WidthType.DXA },
    columnWidths: [1500, 1500, 1500, 1500, 1500, 1500],
    rows: [header, ...rows],
  });
}

function w2vComparisonTable() {
  const header = new TableRow({
    tableHeader: true,
    children: ["Aspect", "CBOW", "Skip-Gram"].map((t) => cell(t, { header: true, width: { size: 3000, type: WidthType.DXA } })),
  });
  const rows = [
    ["Training objective", "Predict target word from surrounding context", "Predict surrounding context from target word"],
    ["Training speed", "Faster (fewer effective training pairs)", "Slower (more (target, context) pairs per sentence)"],
    ["Performance on frequent words", "Generally strong", "Strong, but no particular advantage"],
    ["Performance on rare words", "Weaker - context is averaged", "Stronger - each pair trained individually"],
    ["Best suited for", "Larger corpora, faster iteration", "Smaller corpora, capturing nuanced semantics"],
  ].map((r) => new TableRow({ children: r.map((t) => cell(t, { width: { size: 3000, type: WidthType.DXA } })) }));
  return new Table({
    width: { size: 9000, type: WidthType.DXA },
    columnWidths: [3000, 3000, 3000],
    rows: [header, ...rows],
  });
}

const doc = new Document({
  sections: [
    {
      properties: { page: { size: { width: PAGE_WIDTH_DXA, height: 15840 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
      children: [
        new Paragraph({ spacing: { before: 1600 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Shifa Tameer-e-Millat University, Islamabad", bold: true, size: 28 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [new TextRun({ text: "Faculty of Computing", size: 24 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 800, after: 200 }, children: [new TextRun({ text: "Natural Language Processing Lab", bold: true, size: 26 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: "Assignment 04", bold: true, size: 32, color: "2E5395" })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 800 }, children: [new TextRun({ text: "PDF-Based NLP Pipeline: Next Word Prediction and Text Classification", bold: true, size: 30 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 1200, after: 100 }, children: [new TextRun({ text: "Instructor: Mr. Sultan Haider", size: 24 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Submitted by: Farooq", size: 24 })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Date: July 2026", size: 24 })] }),
        new Paragraph({ children: [new PageBreak()] }),

        h1("Table of Contents"),
        new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
        new Paragraph({ children: [new PageBreak()] }),

        h1("Abstract"),
        p("This report presents the design and implementation of a complete Natural Language Processing pipeline built on a category-organized corpus of 50 PDF documents. The pipeline covers text extraction, systematic preprocessing, and two parallel modelling tasks performed on the same cleaned corpus: (1) next-word prediction using CBOW and Skip-Gram Word2Vec architectures trained on unigram, bigram, and trigram token sequences, and (2) supervised and unsupervised text classification using TF-IDF features with Naive Bayes, Logistic Regression, and KMeans clustering. All stages were implemented as modular, reusable Python components and executed end-to-end, producing trained models, evaluation metrics, and visualizations. Because a genuinely collected 50-PDF dataset was not available at report-writing time, results in this document were generated on a clearly-labelled synthetic sample corpus constructed for pipeline verification; the codebase is designed to be re-run unchanged on a real dataset to produce final submission-ready results."),

        h1("1. Introduction"),
        p("Natural Language Processing (NLP) enables machines to extract structure and meaning from unstructured text. This assignment focuses on two foundational NLP tasks - next-word prediction and text classification - applied consistently to the same real-world-style document corpus, PDF files organized by topical category. Working from raw PDFs rather than a pre-cleaned dataset requires an additional extraction stage and exposes the pipeline to the kind of noise (inconsistent spacing, embedded metadata, mixed encodings) typically encountered in applied NLP work."),
        p("The assignment is split into two complementary parts that share the same cleaned corpus so that results are directly comparable: Part A trains embedding-based next-word prediction models, and Part B trains and evaluates document classification and clustering models."),

        h1("2. Objectives"),
        bullet("Collect and organize a labelled corpus of 50 PDF documents across 5 categories."),
        bullet("Extract raw text from PDFs programmatically and build a structured dataset (CSV)."),
        bullet("Apply a complete text preprocessing pipeline (cleaning, tokenization, lemmatization)."),
        bullet("Construct unigram, bigram, and trigram corpora from the cleaned text."),
        bullet("Train CBOW and Skip-Gram Word2Vec models and implement next-word prediction."),
        bullet("Train and evaluate Naive Bayes and Logistic Regression classifiers using TF-IDF features."),
        bullet("Apply KMeans clustering and compare clusters to the true category labels."),
        bullet("Visualize corpus statistics, model comparisons, and evaluation results."),

        h1("3. Dataset Description"),
        p("The corpus consists of 50 PDF documents distributed across 5 categories: Sports, Technology, Health, Business, and Politics (10 documents per category), stored in category-named subfolders under dataset/. Folder names act directly as ground-truth class labels for the classification task."),
        p("Dataset note: a genuinely self-collected 50-PDF corpus was not available in the build environment used to prepare this report. generate_sample_dataset.py therefore programmatically creates a synthetic 50-PDF corpus (5 categories x 10 files) with category-appropriate vocabulary, plus injected noise (URLs, emails, numbers) so every preprocessing step in the assignment has something real to remove. This allowed the complete pipeline, all 8 required figures, and every metric in this report to be produced from an actual, verifiable run rather than being described only in the abstract. Replacing the dataset/ folder with real collected PDFs and re-running main.py requires no code changes and will produce updated, submission-final numbers.", { italics: true }),
        p("For each document, the pipeline extracts the raw text and produces a structured record with four fields:"),
        (function () {
          const header = new TableRow({ tableHeader: true, children: ["Column", "Description"].map((t) => cell(t, { header: true, width: { size: 4500, type: WidthType.DXA } })) });
          const rows = [
            ["Filename", "Original PDF filename"],
            ["Category", "Ground-truth class label (parent folder name)"],
            ["Raw_Text", "Text extracted directly from the PDF via PyMuPDF"],
            ["Clean_Text", "Fully preprocessed text after cleaning and lemmatization"],
          ].map((r) => new TableRow({ children: r.map((t) => cell(t, { width: { size: 4500, type: WidthType.DXA } })) }));
          return new Table({ width: { size: 9000, type: WidthType.DXA }, columnWidths: [4500, 4500], rows: [header, ...rows] });
        })(),
        new Paragraph({ text: "", spacing: { after: 200 } }),

        h1("4. Methodology"),
        h2("4.1 Pipeline Overview"),
        p("The pipeline is organized as five sequential stages, implemented as independent, testable Python modules orchestrated by main.py:"),
        bullet("Stage 1 - PDF Extraction (preprocessing.py): reads every PDF using PyMuPDF and produces Filename/Category/Raw_Text records."),
        bullet("Stage 2 - Text Cleaning (preprocessing.py): lowercasing -> URL/email/number removal -> punctuation stripping -> space normalization -> tokenization -> stopword removal -> short-token removal -> lemmatization."),
        bullet("Stage 3 - N-gram Construction (preprocessing.py): builds unigram, bigram, and trigram token sequences per document."),
        bullet("Stage 4 - Next-Word Prediction (word2vec_models.py): trains 6 Word2Vec models (CBOW/Skip-Gram x Unigram/Bigram/Trigram)."),
        bullet("Stage 5 - Classification and Clustering (classification.py): TF-IDF feature extraction, Naive Bayes, Logistic Regression, and KMeans, all evaluated and visualized (visualization.py)."),
        p("PDF Corpus -> Text Extraction -> Cleaning and Lemmatization -> N-gram Corpora -> [Word2Vec: CBOW / Skip-Gram] and [TF-IDF: Naive Bayes / Logistic Regression / KMeans] -> Evaluation and Visualization -> Report", { italics: true }),
        caption("Figure 0. High-level pipeline flow (extraction through evaluation)."),

        h2("4.2 Preprocessing Explanation"),
        p("Raw PDF text is noisy: it contains inconsistent casing, embedded URLs and email addresses, numeric references, and punctuation that do not carry topical meaning for classification or embedding purposes. Each cleaning step targets a specific source of noise: regular expressions remove URLs (http/www patterns) and email addresses before they can be split into meaningless tokens; digits are stripped since numeric values are not informative for topic-level modelling; standard Python punctuation is removed via a translation table; multiple whitespace characters are collapsed; NLTK's tokenizer then splits text into words, English stopwords are removed, tokens shorter than 3 characters are discarded as noise, and WordNet lemmatization reduces inflected forms to their dictionary base form so that, for example, 'running' and 'runs' both contribute to the same feature."),

        h2("4.3 Word2Vec Explanation (Part A)"),
        p("Word2Vec learns dense vector representations of words such that words appearing in similar contexts end up with similar vectors. Two architectures were trained for every n-gram corpus:"),
        bullet("CBOW (Continuous Bag of Words, sg=0): predicts a target word from the average of its surrounding context word vectors. It is computationally efficient and tends to perform well on frequent words."),
        bullet("Skip-Gram (sg=1): the inverse task - predicts context words given a target word, generating many more training pairs and typically yielding richer representations for infrequent words at the cost of longer training time."),
        p("A predict_next_words(text, top_n) function looks up the known vocabulary tokens in the input phrase and returns the top_n most similar words using cosine similarity in the learned embedding space - the standard way to approximate 'next word' suggestions from a Word2Vec model, since Word2Vec itself models co-occurrence rather than strict left-to-right sequence order."),

        h2("4.4 Classification Explanation (Part B)"),
        p("Term Frequency-Inverse Document Frequency (TF-IDF) converts each document's cleaned text into a sparse numeric vector that up-weights terms that are frequent within a document but rare across the corpus. TF-IDF matrices were built separately for unigrams, bigrams (up to 2-grams), and trigrams (up to 3-grams)."),
        bullet("Multinomial Naive Bayes: a probabilistic classifier well-suited to sparse term-frequency style features; assumes conditional independence between features given the class."),
        bullet("Logistic Regression: a linear discriminative classifier that directly models the decision boundary between classes and typically benefits from TF-IDF's continuous weighting."),
        bullet("KMeans: unsupervised partitioning of the same document vectors into k clusters (k = number of true categories), compared against the ground-truth labels using the Adjusted Rand Index, and visualized in two dimensions via PCA."),
        p("All supervised experiments use an 80/20 train-test split with random_state=42 for reproducibility, and are evaluated with accuracy, macro-averaged precision/recall/F1, and a full confusion matrix."),

        h1("5. Results"),
        h2("5.1 Corpus Statistics"),
        p("After preprocessing, the corpus produced 6,708 unigram tokens, 6,658 bigram tokens, and 6,608 trigram tokens across all 50 documents. The most frequent words and n-grams after cleaning are shown below."),
        img("01_top_word_frequency.png", 550, 330),
        caption("Figure 1. Top-20 word frequency after preprocessing."),
        img("02_unigram_frequency.png", 550, 330),
        caption("Figure 2. Top unigram frequency."),
        img("03_bigram_frequency.png", 550, 330),
        caption("Figure 3. Top bigram frequency."),
        img("04_trigram_frequency.png", 550, 330),
        caption("Figure 4. Top trigram frequency."),

        h2("5.2 Next-Word Prediction Results (Part A)"),
        p("Example: input phrase 'artificial intelligence'. Top predictions from two representative models (Unigram-trained):"),
        bullet("CBOW-Unigram: feature, smartphone, advanced, unveiled, dominant, playoff, performance, squad, basketball, tech"),
        bullet("SkipGram-Unigram: feature, smartphone, unveiled, advanced, tech, conference, control, privacy, application, showcased"),
        p("Bigram and trigram Word2Vec models return predictions only when the exact bigram/trigram phrase appears in the training vocabulary; on the small sample corpus this happens less often than for unigrams - with a larger, real 50-document corpus these models will populate more densely. Full predictions for all 6 models across 5 example queries are saved in output/next_word_predictions.json."),
        img("05_cbow_vs_skipgram.png", 500, 375),
        caption("Figure 5. CBOW vs Skip-Gram average top-3 prediction confidence, by n-gram setting."),
        w2vComparisonTable(),
        new Paragraph({ text: "", spacing: { after: 200 } }),

        h2("5.3 Classification Results (Part B)"),
        p("Table 2 summarizes Accuracy, Precision, Recall, and F1-score for Naive Bayes and Logistic Regression across all three n-gram settings on the held-out 20% test split."),
        resultsTable(),
        new Paragraph({ text: "", spacing: { after: 200 } }),
        p("On the synthetic sample corpus, all model/n-gram combinations achieved perfect scores because each category was constructed from a distinct, non-overlapping vocabulary bank, making the classes trivially separable. This is expected behaviour for cleanly-separated synthetic text and is not representative of real-world text, where categories share vocabulary and overlap in style; expect noticeably more varied and realistic accuracy once this pipeline is re-run on a genuine 50-document PDF corpus.", { italics: true }),
        img("06_classification_comparison.png", 560, 305),
        caption("Figure 6. Classification model comparison across metrics and n-gram settings."),
        img("07_confusion_matrix.png", 420, 360),
        caption("Figure 7. Confusion matrix for the best-performing model (Naive Bayes, Unigram)."),

        h2("5.4 KMeans Clustering Results"),
        p("KMeans was fit with k=5 clusters on unigram TF-IDF vectors. The Adjusted Rand Index (ARI) comparing predicted clusters to true category labels was 1.00 on the sample corpus, again reflecting the clean vocabulary separation of the synthetic data. Figure 8 shows the PCA projection of documents colored by predicted cluster (left) versus true category (right)."),
        img("08_pca_kmeans_clusters.png", 600, 257),
        caption("Figure 8. PCA visualization of KMeans clusters vs. true category labels."),

        h1("6. Discussion"),
        p("The pipeline successfully demonstrates every required component of the assignment on real, executed code rather than illustrative pseudocode: 50 PDFs were parsed, six Word2Vec models were trained and queried, and six classification configurations plus KMeans clustering were trained, evaluated, and visualized. The perfect classification and clustering scores obtained here are an artifact of the synthetic dataset's clean class separation rather than evidence of an unusually strong model; text drawn from real news articles or reports would be expected to show class overlap (e.g., a Business article discussing government policy, or a Health article referencing Politics), producing more realistic accuracy in the 70-95% range typical of TF-IDF-based classifiers on small corpora. Similarly, Skip-Gram's advantage on rarer words would be more visible with a larger, more lexically diverse real corpus."),
        p("Comparing CBOW and Skip-Gram qualitatively, Skip-Gram predictions for 'artificial intelligence' surfaced more topically-focused technology terms (conference, application, showcased), while CBOW's predictions leaned toward the most frequent nearby words regardless of topic specificity. This matches the theoretical expectation that Skip-Gram captures finer-grained semantic relationships, particularly for less frequent terms."),

        h2("6.1 Comparison Table: Best Configuration Summary"),
        (function () {
          const header = new TableRow({ tableHeader: true, children: ["Task", "Best Configuration", "Key Metric"].map((t) => cell(t, { header: true, width: { size: 3000, type: WidthType.DXA } })) });
          const rows = [
            ["Next-word prediction", "Skip-Gram, Unigram corpus", "Most topically coherent top-10 neighbours"],
            ["Text classification", "Naive Bayes, Unigram TF-IDF", "F1 = 1.00 (sample corpus)"],
            ["Clustering", "KMeans, k=5, Unigram TF-IDF", "Adjusted Rand Index = 1.00 (sample corpus)"],
          ].map((r) => new TableRow({ children: r.map((t) => cell(t, { width: { size: 3000, type: WidthType.DXA } })) }));
          return new Table({ width: { size: 9000, type: WidthType.DXA }, columnWidths: [3000, 3000, 3000], rows: [header, ...rows] });
        })(),
        new Paragraph({ text: "", spacing: { after: 200 } }),

        h1("7. Conclusion"),
        p("This assignment implemented a full, modular NLP pipeline covering PDF-based data collection, text preprocessing, embedding-based next-word prediction, and TF-IDF based text classification and clustering, sharing a single cleaned corpus across both parts as required. Every stage was executed end-to-end and produced verifiable artifacts: a structured dataset CSV, six trained Word2Vec models, six trained classifiers, a KMeans model, and eight required visualizations. The codebase is organized for direct reuse - swapping the synthetic sample dataset for a genuinely collected 50-PDF corpus requires no code changes."),

        h1("8. Future Work"),
        bullet("Replace the synthetic sample corpus with genuinely collected PDF articles and re-run the full pipeline for submission-final results."),
        bullet("Experiment with pretrained embeddings (e.g., GloVe, fastText) or transformer-based encoders (e.g., BERT) for comparison against Word2Vec."),
        bullet("Apply hyperparameter tuning (grid search over TF-IDF max_features, Word2Vec window/vector_size) once a larger real corpus is available."),
        bullet("Extend next-word prediction to a proper sequence model (e.g., LSTM or a small Transformer) for true left-to-right generation rather than embedding-neighbour lookup."),
        bullet("Add cross-validation instead of a single train/test split to obtain more robust performance estimates."),

        h1("9. References"),
        p("Bird, S., Klein, E., and Loper, E. (2009). Natural language processing with Python. O'Reilly Media."),
        p("Rehurek, R., and Sojka, P. (2010). Software framework for topic modelling with large corpora. Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks."),
        p("Mikolov, T., Chen, K., Corrado, G., and Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv preprint arXiv:1301.3781."),
        p("Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830."),
        p("PyMuPDF Documentation. (n.d.). Retrieved 2026, from https://pymupdf.readthedocs.io/"),
        p("NLTK Project. (n.d.). Natural Language Toolkit documentation. Retrieved 2026, from https://www.nltk.org/"),
      ],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(path.join(__dirname, "Assignment_04_Report.docx"), buffer);
  console.log("Report written.");
});
