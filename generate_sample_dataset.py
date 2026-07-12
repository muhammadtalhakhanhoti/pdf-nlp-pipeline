"""
generate_sample_dataset.py
---------------------------
Generates a SYNTHETIC sample corpus of 50 PDF files (5 categories x 10 files)
so the full pipeline can be executed, tested, and demonstrated end-to-end.

IMPORTANT FOR SUBMISSION:
This script exists only because a real, self-collected 50-PDF dataset was not
available in this environment. Replace the contents of dataset/<Category>/
with your own genuinely collected PDF files (news articles, reports, blog
posts, etc.) and re-run main.py to get results based on real data.
"""

import os
import random
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

random.seed(42)

OUTPUT_DIR = "dataset"

# Sentence banks per category - enough lexical variety for demo word2vec / tfidf
SENTENCE_BANKS = {
    "Sports": [
        "The football team secured a thrilling victory in the final match of the season.",
        "The coach praised the players for their discipline and teamwork during training.",
        "A record breaking sprint at the athletics championship stunned the crowd.",
        "The basketball squad advanced to the playoffs after a dominant performance.",
        "Fans celebrated as the striker scored a stunning goal in the last minute.",
        "The cricket tournament attracted thousands of spectators to the stadium.",
        "Injury concerns forced the star player to withdraw from the tennis tournament.",
        "The championship trophy was awarded after an intense penalty shootout.",
        "Young athletes trained rigorously to qualify for the national league.",
        "The referee made a controversial decision that changed the outcome of the game.",
        "The swimming team broke multiple records at the regional competition.",
        "A new sponsorship deal will boost funding for youth sports programs.",
        "The marathon route wound through the city center attracting huge crowds.",
        "Analysts debated the transfer strategy adopted by the football club.",
        "The boxing match ended with a unanimous decision after twelve rounds."
    ],
    "Technology": [
        "The company unveiled a new smartphone with advanced artificial intelligence features.",
        "Researchers developed a machine learning algorithm that improves prediction accuracy.",
        "Cloud computing platforms continue to transform how businesses store data.",
        "The startup raised significant funding to expand its software development team.",
        "Cybersecurity experts warned about vulnerabilities in outdated network systems.",
        "Engineers designed a robotic system capable of autonomous navigation.",
        "The latest processor chip offers faster performance and lower power consumption.",
        "Developers released an open source framework for building neural networks.",
        "Wearable devices now monitor health metrics using embedded sensors.",
        "The tech conference showcased innovations in virtual reality and augmented reality.",
        "A breakthrough in quantum computing promises faster computation for complex problems.",
        "The application uses natural language processing to understand user queries.",
        "Autonomous vehicles rely on sensor fusion and deep learning models.",
        "The software update introduced new privacy controls for user data.",
        "Data scientists trained a model to detect anomalies in network traffic."
    ],
    "Health": [
        "Doctors recommend regular exercise and a balanced diet for long term wellness.",
        "The hospital introduced a new program to improve patient care and recovery.",
        "Researchers published a study linking sleep quality to mental health outcomes.",
        "Vaccination campaigns have significantly reduced the spread of infectious disease.",
        "Nutritionists emphasized the importance of hydration during physical activity.",
        "The clinic expanded its services to provide affordable mental health support.",
        "A new treatment method showed promising results in clinical trials.",
        "Public health officials urged citizens to practice preventive hygiene measures.",
        "The study examined the effects of stress on cardiovascular health.",
        "Medical professionals highlighted early screening as key to disease prevention.",
        "The wellness program encourages employees to maintain a healthy lifestyle.",
        "Advances in medical imaging allow doctors to detect conditions earlier.",
        "The research team investigated the benefits of a plant based diet.",
        "Health authorities launched an awareness campaign about mental wellbeing.",
        "The therapy session focused on techniques to manage anxiety and stress."
    ],
    "Business": [
        "The company reported strong quarterly earnings driven by increased sales.",
        "Investors reacted positively to the merger announcement between the two firms.",
        "The startup pitched its business model to a panel of venture capitalists.",
        "Market analysts predict steady growth in the retail sector next year.",
        "The corporation announced layoffs as part of a broader restructuring plan.",
        "Small businesses benefited from new government funding initiatives.",
        "The stock market experienced volatility following the interest rate decision.",
        "Executives outlined a strategy to expand operations into international markets.",
        "The supply chain disruption affected manufacturing schedules across industries.",
        "A new partnership aims to strengthen distribution channels for the brand.",
        "The annual report highlighted improvements in operational efficiency.",
        "Consumer spending trends shifted as inflation impacted household budgets.",
        "The entrepreneur launched a crowdfunding campaign to finance the venture.",
        "Analysts reviewed the company's financial statements before the shareholder meeting.",
        "The firm adopted a sustainable business strategy to reduce operational costs."
    ],
    "Politics": [
        "The parliament passed a new bill addressing environmental regulations.",
        "The president announced a policy reform aimed at improving public education.",
        "Voters turned out in large numbers for the national election.",
        "The senate debated the proposed budget for the upcoming fiscal year.",
        "Diplomats met to discuss trade agreements between the two nations.",
        "The government launched an initiative to combat corruption in public offices.",
        "Opposition leaders criticized the administration's handling of the economic crisis.",
        "Citizens participated in a peaceful rally demanding electoral reform.",
        "The council approved funding for infrastructure projects in rural areas.",
        "International leaders gathered at the summit to address climate policy.",
        "The minister outlined new measures to strengthen national security.",
        "Political analysts discussed the implications of the recent policy shift.",
        "The campaign focused on healthcare reform and job creation promises.",
        "Lawmakers negotiated amendments to the proposed immigration legislation.",
        "The committee reviewed proposals for reforming the judicial system."
    ],
}

FOOTER_URLS = ["https://example-news.com/article", "Contact: info@example-corp.com", "Ref: 2025-Report-{}"]


def make_pdf_text(category, doc_index):
    bank = SENTENCE_BANKS[category]
    n_sentences = random.randint(14, 20)
    sentences = [random.choice(bank) for _ in range(n_sentences)]
    body = " ".join(sentences)
    # inject some noise the preprocessing step must clean (urls, emails, numbers, punctuation)
    noise = (
        f" For more details visit https://example-news.com/{category.lower()}/{doc_index} "
        f"or email contact{doc_index}@example.com. This article was updated in 2026, "
        f"reference number {random.randint(1000,9999)}."
    )
    return f"{category} Report #{doc_index}\n\n{body}{noise}"


def write_pdf(path, title, text):
    c = canvas.Canvas(path, pagesize=LETTER)
    width, height = LETTER
    margin = 1 * inch
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin, height - margin, title)
    c.setFont("Helvetica", 10)
    y = height - margin - 30
    words = text.split(" ")
    line = ""
    for w in words:
        if len(line) + len(w) + 1 > 95:
            c.drawString(margin, y, line)
            y -= 14
            line = w
            if y < margin:
                c.showPage()
                c.setFont("Helvetica", 10)
                y = height - margin
        else:
            line = (line + " " + w).strip()
    if line:
        c.drawString(margin, y, line)
    c.save()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    total = 0
    for category in SENTENCE_BANKS:
        cat_dir = os.path.join(OUTPUT_DIR, category)
        os.makedirs(cat_dir, exist_ok=True)
        for i in range(1, 11):  # 10 docs per category = 50 total
            text = make_pdf_text(category, i)
            path = os.path.join(cat_dir, f"{category.lower()}_{i:02d}.pdf")
            write_pdf(path, f"{category} Document {i}", text)
            total += 1
    print(f"Generated {total} sample PDF files across {len(SENTENCE_BANKS)} categories in '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
