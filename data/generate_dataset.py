"""
Synthetic Russian HR dataset generator.
Creates 50 resumes (10 per domain) and 15 vacancies (3 per domain).
Also creates ground_truth.json for evaluation.

Run:  python data/generate_dataset.py
"""
from __future__ import annotations
import json
import random
from pathlib import Path

random.seed(42)

DOMAINS = ["it", "finance", "hr", "marketing", "oil_gas"]

# ── IT domain ──────────────────────────────────────────────────────────────────
IT_NAMES = [
    "Иванов Алексей Сергеевич", "Петрова Елена Дмитриевна", "Сидоров Михаил Андреевич",
    "Козлов Дмитрий Игоревич", "Новикова Анастасия Павловна", "Морозов Артём Владимирович",
    "Волкова Ксения Александровна", "Лебедев Никита Евгеньевич", "Соколов Игорь Николаевич",
    "Попова Дарья Сергеевна",
]
IT_TITLES = [
    "Senior Python Developer", "Data Scientist", "DevOps Engineer",
    "Backend Developer", "ML Engineer", "Platform Engineer",
    "Python Developer", "Data Engineer", "Software Architect", "Tech Lead",
]
IT_COMPANIES = ["Сбербанк", "Яндекс", "VK", "Газпромнефть ЦР", "Тинькофф", "МТС", "Ростелеком", "1С", "EPAM", "Ozon"]
IT_SKILLS_POOL = [
    ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "Kubernetes", "Kafka", "gRPC"],
    ["Python", "Django", "PostgreSQL", "Celery", "RabbitMQ", "Docker"],
    ["Python", "PyTorch", "TensorFlow", "scikit-learn", "pandas", "numpy", "MLflow", "Airflow"],
    ["Kubernetes", "Helm", "Terraform", "Ansible", "CI/CD", "GitLab CI", "Docker", "Linux"],
    ["Python", "Spark", "Airflow", "dbt", "ClickHouse", "S3", "Kafka"],
    ["Go", "Python", "gRPC", "Kubernetes", "PostgreSQL", "Redis"],
    ["Python", "LangChain", "OpenAI API", "vector search", "RAG", "FAISS"],
    ["Java", "Spring Boot", "Kafka", "PostgreSQL", "Docker"],
    ["Python", "FastAPI", "MongoDB", "Redis", "Docker", "Prometheus", "Grafana"],
    ["Python", "SQL", "Pandas", "Power BI", "Tableau", "Airflow"],
]

FINANCE_NAMES = [
    "Смирнов Павел Олегович", "Кузнецова Ирина Аркадьевна", "Попов Роман Викторович",
    "Захарова Наталья Юрьевна", "Орлов Константин Андреевич", "Белова Татьяна Михайловна",
    "Фёдоров Антон Сергеевич", "Голубева Ольга Игоревна", "Степанов Владислав Петрович",
    "Николаева Юлия Анатольевна",
]
FINANCE_TITLES = [
    "Финансовый аналитик", "Старший бухгалтер", "Риск-менеджер", "CFO", "Казначей",
    "Аналитик данных (финансы)", "Финансовый контролёр", "Аудитор", "Инвестиционный аналитик", "Финансовый менеджер",
]
FINANCE_COMPANIES = ["ВТБ", "Сбербанк", "Альфа-Банк", "ЛУКОЙЛ", "Газпром нефть", "Норникель", "Ernst & Young", "Deloitte", "ПАО Россети", "МТС Банк"]
FINANCE_SKILLS_POOL = [
    ["1С:ERP", "Excel", "Power BI", "МСФО", "РСБУ", "финансовое моделирование"],
    ["МСФО", "РСБУ", "аудит", "налоговое право", "SAP FI", "1С"],
    ["риск-менеджмент", "Basel III", "VaR", "Python", "SQL", "R"],
    ["бюджетирование", "FP&A", "Excel", "Power BI", "финансовый анализ", "управленческий учёт"],
    ["казначейство", "Swift", "управление ликвидностью", "Excel", "Bloomberg"],
    ["Python", "SQL", "Power BI", "финансовый анализ", "финансовое моделирование"],
    ["управленческий учёт", "МСФО", "1С", "Excel", "финансовый контроль"],
    ["внутренний аудит", "COSO", "SOX", "рискориентированный аудит", "Excel"],
    ["DCF-модели", "LBO", "M&A", "Bloomberg", "Excel", "финансовое моделирование"],
    ["бюджетирование", "МСФО", "управленческий учёт", "1С:ERP", "Excel", "SAP"],
]

HR_NAMES = [
    "Романова Светлана Владимировна", "Тихонов Максим Алексеевич", "Дмитриева Кристина Николаевна",
    "Власов Сергей Игоревич", "Крылова Марина Юрьевна", "Зайцев Евгений Олегович",
    "Соловьёва Анжелика Дмитриевна", "Борисов Илья Павлович", "Ковалёва Наталья Васильевна",
    "Казаков Алексей Борисович",
]
HR_TITLES = [
    "HR Business Partner", "Руководитель отдела подбора", "Рекрутер (IT)", "HR-менеджер",
    "Head of HR", "Talent Acquisition Manager", "C&B специалист", "L&D менеджер",
    "HR-директор", "HR-аналитик",
]
HR_COMPANIES = ["Яндекс", "Сбербанк", "Газпромнефть", "Авито", "Ozon", "X5 Retail Group", "МТС", "Леруа Мерлен", "Додо Пицца", "АльфаСтрахование"]
HR_SKILLS_POOL = [
    ["рекрутинг", "Boolean Search", "LinkedIn Recruiter", "HRBP", "onboarding", "HR-аналитика"],
    ["массовый подбор", "ATS", "воронка найма", "KPI рекрутера", "работа с hh.ru"],
    ["IT-рекрутинг", "Boolean Search", "GitHub", "LinkedIn Recruiter", "sourcing"],
    ["HR-политики", "ТК РФ", "кадровое делопроизводство", "onboarding", "C&B"],
    ["стратегический HR", "OKR", "change management", "организационный дизайн", "HRBP"],
    ["Talent Acquisition", "EVP", "branding работодателя", "LinkedIn", "sourcing"],
    ["компенсации и льготы", "грейдирование", "Mercer", "рыночный анализ зарплат"],
    ["обучение и развитие", "LMS", "оценка персонала", "ассессмент-центр", "T&D"],
    ["HR-стратегия", "организационное развитие", "управление изменениями", "C&B"],
    ["HR-аналитика", "Power BI", "Python", "дашборды", "воронка найма", "ATS"],
]

MARKETING_NAMES = [
    "Григорьева Вероника Олеговна", "Чернов Артём Максимович", "Пономарёва Екатерина Александровна",
    "Куликов Станислав Евгеньевич", "Яковлева Алина Дмитриевна", "Денисов Кирилл Андреевич",
    "Панова Валерия Игоревна", "Суворов Игорь Петрович", "Нечаева Марина Сергеевна",
    "Тарасов Антон Васильевич",
]
MARKETING_TITLES = [
    "Product Marketing Manager", "Digital Marketing Manager", "SMM-специалист", "SEO-аналитик",
    "Performance-маркетолог", "Brand Manager", "Content Manager", "Head of Marketing",
    "Growth Hacker", "CRM-маркетолог",
]
MARKETING_COMPANIES = ["Яндекс", "VK", "Ozon", "Wildberries", "СберМаркетинг", "Leroy Merlin", "Unilever", "L'Oréal", "Avito", "Delivery Club"]
MARKETING_SKILLS_POOL = [
    ["product marketing", "GTM-стратегия", "positioning", "SQL", "Amplitude", "A/B тестирование"],
    ["performance marketing", "Google Ads", "Яндекс.Директ", "myTarget", "аналитика"],
    ["SMM", "контент-стратегия", "Instagram", "VK", "Telegram", "таргетированная реклама"],
    ["SEO", "Google Analytics", "Яндекс.Метрика", "технический SEO", "контент"],
    ["CPA", "Facebook Ads", "Google Ads", "attribution", "ROI-аналитика"],
    ["бренд-менеджмент", "positioning", "исследования аудитории", "brand book", "NPS"],
    ["контент-маркетинг", "SEO", "редактирование", "SMM", "email-маркетинг"],
    ["performance marketing", "data-driven", "SQL", "BI-аналитика", "Unit-экономика"],
    ["growth hacking", "CRO", "A/B тестирование", "retention", "Product Analytics"],
    ["CRM", "email-маркетинг", "сегментация", "Mindbox", "CDP", "SQL"],
]

OIL_GAS_NAMES = [
    "Шевченко Виктор Николаевич", "Мартынова Анна Сергеевна", "Егоров Андрей Викторович",
    "Осипова Людмила Павловна", "Кириллов Василий Александрович", "Жукова Наталья Борисовна",
    "Комаров Дмитрий Юрьевич", "Рыбакова Светлана Геннадьевна", "Антонов Павел Игоревич",
    "Сергеева Ольга Дмитриевна",
]
OIL_GAS_TITLES = [
    "Технолог нефтепереработки", "Геолог", "Специалист по промышленной безопасности",
    "Инженер-технолог", "Руководитель проекта (нефтегаз)", "Специалист по ГРП",
    "Геофизик", "Начальник ЦДНГ", "Специалист по охране труда", "Нефтяник-разработчик",
]
OIL_GAS_COMPANIES = ["Газпром нефть", "ЛУКОЙЛ", "Роснефть", "Сургутнефтегаз", "Татнефть", "Транснефть", "НОВАТЭК", "РуссНефть", "Газпром", "Bashneft"]
OIL_GAS_SKILLS_POOL = [
    ["нефтепереработка", "АСУТП", "технологические регламенты", "Хемкад", "AutoCAD"],
    ["геология нефти и газа", "Petrel", "подсчёт запасов", "ГИС", "структурное моделирование"],
    ["промышленная безопасность", "ПБ 08-624", "проверки Ростехнадзора", "СУОТ"],
    ["инжиниринг", "AutoCAD", "технологические расчёты", "АСУТП", "SAP PM"],
    ["управление проектами", "PMBok", "нефтегаз", "CAPEX", "ТЭО", "HSE"],
    ["ГРП", "стимуляция скважин", "нефтепромысловая геология", "Well-Frac", "Excel"],
    ["геофизика", "интерпретация ГИС", "Landmark", "сейсмика", "3D-моделирование"],
    ["разработка месторождений", "симуляторы пластов", "Eclipse", "Petrel", "добыча нефти"],
    ["охрана труда", "СУОТ", "ISO 45001", "расследование несчастных случаев", "СИЗ"],
    ["геологическое моделирование", "Petrel", "SLB", "построение 3D-моделей", "Python"],
]

UNIVERSITIES = [
    "МГУ им. М.В. Ломоносова", "СПбГУ", "МФТИ", "НИУ ВШЭ", "МГТУ им. Н.Э. Баумана",
    "РГУ нефти и газа им. И.М. Губкина", "УрФУ", "КФУ", "НГТУ", "ТюмГУ",
    "РЭУ им. Г.В. Плеханова", "ФУ при Правительстве РФ",
]
DEGREES = ["Бакалавр", "Магистр", "Специалист"]
CITIES = ["Москва", "Санкт-Петербург", "Екатеринбург", "Тюмень", "Новосибирск", "Казань", "Уфа", "Пермь"]

SOFT_SKILLS = [
    "Командная работа", "Коммуникабельность", "Аналитическое мышление",
    "Управление временем", "Решение проблем", "Лидерство", "Стрессоустойчивость",
    "Инициативность", "Ориентация на результат", "Обучаемость",
]


def _make_resumes(names, titles, companies, skills_pool, domain, start_id=0):
    resumes = []
    for i, name in enumerate(names):
        exp_years = random.uniform(1, 12)
        title = titles[i % len(titles)]
        company1 = companies[i % len(companies)]
        company2 = companies[(i + 3) % len(companies)]
        skills_tech = skills_pool[i % len(skills_pool)]
        skills_soft = random.sample(SOFT_SKILLS, k=3)
        age = random.randint(23, 42)
        city = random.choice(CITIES)
        degree = DEGREES[i % len(DEGREES)]
        uni = UNIVERSITIES[i % len(UNIVERSITIES)]

        summary = (
            f"Опытный специалист в области {domain} с {exp_years:.0f} годами опыта. "
            f"Последняя должность: {title} в компании {company1}. "
            f"Ключевые компетенции: {', '.join(skills_tech[:4])}."
        )

        resumes.append({
            "id": f"resume_{start_id + i + 1:03d}",
            "name": name,
            "age": age,
            "city": city,
            "phone": f"+7 (9{random.randint(10,99)}) {random.randint(100,999)}-{random.randint(10,99)}-{random.randint(10,99)}",
            "email": f"{name.split()[0].lower()}.{name.split()[1].lower()}@mail.ru",
            "summary": summary,
            "education": {
                "university": uni,
                "faculty": "Профильный факультет",
                "degree": degree,
                "graduation_year": 2024 - int(exp_years) - random.randint(0, 2),
            },
            "experience": [
                {
                    "company": company1,
                    "title": title,
                    "start": f"20{random.randint(18, 22)}-{random.randint(1,12):02d}",
                    "end": "наст. время",
                    "description": f"Выполнение функций {title.lower()}: {', '.join(skills_tech[:3])}. Результаты: повышение эффективности на 20%.",
                },
                {
                    "company": company2,
                    "title": f"Специалист",
                    "start": f"20{random.randint(14, 17)}-{random.randint(1,12):02d}",
                    "end": f"20{random.randint(18, 22)}-{random.randint(1,12):02d}",
                    "description": f"Начало карьеры: базовые функции, освоение {skills_tech[0]}.",
                },
            ],
            "skills": {
                "technical": skills_tech,
                "soft": skills_soft,
            },
            "languages": ["Русский (родной)", "Английский (B1)" if i % 2 == 0 else "Английский (B2)"],
            "total_experience_years": round(exp_years, 1),
            "domain": domain,
        })
    return resumes


def make_resumes() -> list[dict]:
    all_resumes = []
    configs = [
        (IT_NAMES, IT_TITLES, IT_COMPANIES, IT_SKILLS_POOL, "it"),
        (FINANCE_NAMES, FINANCE_TITLES, FINANCE_COMPANIES, FINANCE_SKILLS_POOL, "finance"),
        (HR_NAMES, HR_TITLES, HR_COMPANIES, HR_SKILLS_POOL, "hr"),
        (MARKETING_NAMES, MARKETING_TITLES, MARKETING_COMPANIES, MARKETING_SKILLS_POOL, "marketing"),
        (OIL_GAS_NAMES, OIL_GAS_TITLES, OIL_GAS_COMPANIES, OIL_GAS_SKILLS_POOL, "oil_gas"),
    ]
    start = 0
    for args in configs:
        resumes = _make_resumes(*args, start_id=start)
        all_resumes.extend(resumes)
        start += 10
    return all_resumes


def make_vacancies() -> list[dict]:
    return [
        # ── IT ────────────────────────────────────────────────────────────────
        {
            "id": "vacancy_001",
            "title": "Senior Python Backend Developer",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "280 000 — 380 000 ₽",
            "format": "Гибридный",
            "description": "Ищем опытного Python-разработчика для создания высоконагруженных backend-сервисов в команде цифровых продуктов для нефтегазовой отрасли.",
            "requirements": {
                "required_skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Redis"],
                "nice_to_have": ["Kubernetes", "Kafka", "gRPC", "Prometheus"],
                "min_experience_years": 4,
                "education": "Высшее техническое",
            },
            "responsibilities": [
                "Проектирование и разработка RESTful и gRPC API",
                "Разработка высоконагруженных сервисов на Python/FastAPI",
                "Участие в code review и поддержание высокого quality bar",
                "Оптимизация запросов к PostgreSQL",
                "Работа в Agile-команде (Scrum/Kanban)",
            ],
            "domain": "it",
        },
        {
            "id": "vacancy_002",
            "title": "Data Scientist / ML Engineer",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "260 000 — 360 000 ₽",
            "format": "Гибридный",
            "description": "Разработка ML-моделей для задач предиктивного обслуживания оборудования и оптимизации добычи нефти.",
            "requirements": {
                "required_skills": ["Python", "PyTorch", "scikit-learn", "pandas", "SQL"],
                "nice_to_have": ["MLflow", "Airflow", "Spark", "ClickHouse", "Kubernetes"],
                "min_experience_years": 3,
                "education": "Высшее техническое",
            },
            "responsibilities": [
                "Исследование данных и разработка ML-моделей",
                "Внедрение моделей в production",
                "Работа с большими объёмами данных (Spark, ClickHouse)",
                "Коммуникация с бизнес-заказчиками",
            ],
            "domain": "it",
        },
        {
            "id": "vacancy_003",
            "title": "DevOps / Platform Engineer",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "270 000 — 360 000 ₽",
            "format": "Гибридный",
            "description": "Построение и поддержка cloud-native инфраструктуры для платформы цифровых сервисов.",
            "requirements": {
                "required_skills": ["Kubernetes", "Docker", "CI/CD", "Linux", "Terraform"],
                "nice_to_have": ["Helm", "Ansible", "GitLab CI", "Prometheus", "Grafana"],
                "min_experience_years": 3,
                "education": "Высшее техническое",
            },
            "responsibilities": [
                "Поддержка и развитие Kubernetes-кластеров",
                "Разработка CI/CD пайплайнов",
                "IaC с Terraform/Ansible",
                "Мониторинг и алертинг (Prometheus/Grafana)",
            ],
            "domain": "it",
        },
        # ── Finance ───────────────────────────────────────────────────────────
        {
            "id": "vacancy_004",
            "title": "Финансовый аналитик",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "180 000 — 240 000 ₽",
            "format": "Офис",
            "description": "Финансовое планирование и анализ деятельности технологического центра компетенций.",
            "requirements": {
                "required_skills": ["финансовый анализ", "Excel", "МСФО", "финансовое моделирование", "1С"],
                "nice_to_have": ["Power BI", "Python", "SAP", "бюджетирование"],
                "min_experience_years": 3,
                "education": "Высшее экономическое",
            },
            "responsibilities": [
                "Финансовый анализ проектов и бизнес-единиц",
                "Подготовка финансовой отчётности по МСФО/РСБУ",
                "Разработка финансовых моделей",
                "Бюджетирование и план-факт анализ",
            ],
            "domain": "finance",
        },
        {
            "id": "vacancy_005",
            "title": "Риск-менеджер",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "200 000 — 280 000 ₽",
            "format": "Гибридный",
            "description": "Управление операционными и финансовыми рисками цифровых продуктов компании.",
            "requirements": {
                "required_skills": ["риск-менеджмент", "МСФО", "Excel", "финансовый анализ"],
                "nice_to_have": ["Basel III", "Python", "SQL", "VaR"],
                "min_experience_years": 4,
                "education": "Высшее экономическое или юридическое",
            },
            "responsibilities": [
                "Идентификация и оценка рисков",
                "Разработка методологии управления рисками",
                "Подготовка риск-отчётности",
            ],
            "domain": "finance",
        },
        {
            "id": "vacancy_006",
            "title": "Финансовый контролёр",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "190 000 — 250 000 ₽",
            "format": "Офис",
            "description": "Контроль финансовой деятельности, подготовка управленческой отчётности.",
            "requirements": {
                "required_skills": ["МСФО", "РСБУ", "управленческий учёт", "1С", "бюджетирование"],
                "nice_to_have": ["SAP", "Power BI", "Excel", "аудит"],
                "min_experience_years": 3,
                "education": "Высшее экономическое",
            },
            "responsibilities": [
                "Контроль финансовых показателей",
                "Управленческая отчётность",
                "Бюджетный контроль",
            ],
            "domain": "finance",
        },
        # ── HR ────────────────────────────────────────────────────────────────
        {
            "id": "vacancy_007",
            "title": "IT-рекрутер (Talent Acquisition)",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "150 000 — 200 000 ₽",
            "format": "Гибридный",
            "description": "Закрытие IT-вакансий (Python, Data, DevOps) в ГПН-ЦР.",
            "requirements": {
                "required_skills": ["IT-рекрутинг", "Boolean Search", "LinkedIn Recruiter", "sourcing"],
                "nice_to_have": ["hh.ru", "ATS", "HR-аналитика", "брендинг работодателя"],
                "min_experience_years": 2,
                "education": "Высшее",
            },
            "responsibilities": [
                "Самостоятельное закрытие IT-вакансий",
                "Active sourcing на LinkedIn / GitHub",
                "Проведение первичных интервью",
                "Работа с ATS",
            ],
            "domain": "hr",
        },
        {
            "id": "vacancy_008",
            "title": "HR Business Partner",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "180 000 — 250 000 ₽",
            "format": "Гибридный",
            "description": "HRBP для нескольких продуктовых команд в технологическом центре.",
            "requirements": {
                "required_skills": ["HRBP", "рекрутинг", "onboarding", "HR-политики", "ТК РФ"],
                "nice_to_have": ["OKR", "HR-аналитика", "change management", "C&B"],
                "min_experience_years": 4,
                "education": "Высшее",
            },
            "responsibilities": [
                "Партнёрство с руководителями продуктов",
                "Участие в подборе ключевых специалистов",
                "Развитие культуры и вовлечённости",
            ],
            "domain": "hr",
        },
        {
            "id": "vacancy_009",
            "title": "HR-аналитик",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "160 000 — 210 000 ₽",
            "format": "Гибридный",
            "description": "Аналитика HR-данных для поддержки стратегических решений.",
            "requirements": {
                "required_skills": ["HR-аналитика", "Power BI", "SQL", "Excel", "ATS"],
                "nice_to_have": ["Python", "дашборды", "Tableau", "воронка найма"],
                "min_experience_years": 2,
                "education": "Высшее",
            },
            "responsibilities": [
                "Разработка HR-дашбордов",
                "Анализ воронки найма",
                "Формирование регулярной HR-отчётности",
            ],
            "domain": "hr",
        },
        # ── Marketing ─────────────────────────────────────────────────────────
        {
            "id": "vacancy_010",
            "title": "Product Marketing Manager",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "200 000 — 270 000 ₽",
            "format": "Гибридный",
            "description": "Вывод новых цифровых продуктов на рынок, позиционирование и GTM-стратегии.",
            "requirements": {
                "required_skills": ["product marketing", "GTM-стратегия", "positioning", "A/B тестирование"],
                "nice_to_have": ["SQL", "Amplitude", "брендинг", "исследования аудитории"],
                "min_experience_years": 3,
                "education": "Высшее",
            },
            "responsibilities": [
                "Разработка GTM-стратегий для новых продуктов",
                "Позиционирование и messaging",
                "Работа с продуктовыми командами",
            ],
            "domain": "marketing",
        },
        {
            "id": "vacancy_011",
            "title": "Performance Marketing Manager",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "180 000 — 240 000 ₽",
            "format": "Гибридный",
            "description": "Управление digital-каналами для продвижения B2B-продуктов.",
            "requirements": {
                "required_skills": ["performance marketing", "Google Ads", "Яндекс.Директ", "аналитика"],
                "nice_to_have": ["SQL", "Power BI", "A/B тестирование", "attribution"],
                "min_experience_years": 3,
                "education": "Высшее",
            },
            "responsibilities": [
                "Управление рекламными кампаниями",
                "Аналитика эффективности каналов",
                "Оптимизация CPA/ROI",
            ],
            "domain": "marketing",
        },
        {
            "id": "vacancy_012",
            "title": "CRM-маркетолог",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "160 000 — 220 000 ₽",
            "format": "Гибридный",
            "description": "Автоматизация маркетинговых коммуникаций с B2B-клиентами через CRM.",
            "requirements": {
                "required_skills": ["CRM", "email-маркетинг", "сегментация", "SQL"],
                "nice_to_have": ["Mindbox", "CDP", "Python", "retention"],
                "min_experience_years": 2,
                "education": "Высшее",
            },
            "responsibilities": [
                "Настройка CRM-коммуникаций",
                "Сегментация клиентской базы",
                "A/B тесты рассылок",
            ],
            "domain": "marketing",
        },
        # ── Oil & Gas ─────────────────────────────────────────────────────────
        {
            "id": "vacancy_013",
            "title": "Технолог нефтепереработки",
            "company": "Газпромнефть — Цифровые решения (НПЗ)",
            "city": "Москва",
            "salary": "180 000 — 250 000 ₽",
            "format": "Офис",
            "description": "Разработка цифровых двойников технологических процессов НПЗ.",
            "requirements": {
                "required_skills": ["нефтепереработка", "АСУТП", "технологические регламенты", "Хемкад"],
                "nice_to_have": ["AutoCAD", "Python", "SAP PM", "цифровой двойник"],
                "min_experience_years": 3,
                "education": "Высшее техническое",
            },
            "responsibilities": [
                "Разработка технологических регламентов",
                "Расчёты технологических процессов",
                "Участие в проектах цифровизации НПЗ",
            ],
            "domain": "oil_gas",
        },
        {
            "id": "vacancy_014",
            "title": "Геолог / Специалист по моделированию пластов",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Тюмень",
            "salary": "200 000 — 290 000 ₽",
            "format": "Офис",
            "description": "Геологическое и гидродинамическое моделирование для оптимизации разработки месторождений.",
            "requirements": {
                "required_skills": ["геология нефти и газа", "Petrel", "подсчёт запасов", "ГИС"],
                "nice_to_have": ["Eclipse", "Python", "3D-моделирование", "SLB"],
                "min_experience_years": 3,
                "education": "Высшее геологическое или нефтегазовое",
            },
            "responsibilities": [
                "Построение геологических моделей в Petrel",
                "Подсчёт запасов",
                "Анализ ГИС",
            ],
            "domain": "oil_gas",
        },
        {
            "id": "vacancy_015",
            "title": "Специалист по HSE / Промышленной безопасности",
            "company": "Газпромнефть — Цифровые решения",
            "city": "Москва",
            "salary": "160 000 — 220 000 ₽",
            "format": "Офис",
            "description": "Обеспечение соответствия требованиям промышленной безопасности и охраны труда.",
            "requirements": {
                "required_skills": ["промышленная безопасность", "СУОТ", "охрана труда", "ТК РФ"],
                "nice_to_have": ["ISO 45001", "ПБ 08-624", "Ростехнадзор", "расследование НС"],
                "min_experience_years": 2,
                "education": "Высшее техническое или юридическое",
            },
            "responsibilities": [
                "Проведение инструктажей и обучений",
                "Контроль выполнения требований ПБ",
                "Взаимодействие с Ростехнадзором",
            ],
            "domain": "oil_gas",
        },
    ]


def make_ground_truth(vacancies: list[dict], resumes: list[dict]) -> dict:
    """
    Relevance labels: 0=нерелевантно, 1=слабо, 2=релевантно, 3=высокорелевантно.
    Hand-crafted based on domain + skill overlap.
    """
    gt: dict[str, dict[str, int]] = {}

    for vac in vacancies:
        vac_id   = vac["id"]
        vac_dom  = vac["domain"]
        req_sk   = set(s.lower() for s in vac["requirements"]["required_skills"])
        min_exp  = vac["requirements"]["min_experience_years"]
        gt[vac_id] = {}

        for res in resumes:
            res_id  = res["id"]
            res_dom = res["domain"]
            res_sk  = set(s.lower() for s in res["skills"]["technical"] + res["skills"]["soft"])
            res_exp = res["total_experience_years"]

            if res_dom != vac_dom:
                gt[vac_id][res_id] = 0
                continue

            overlap = len(req_sk & res_sk) / max(len(req_sk), 1)
            exp_ok  = 1 if res_exp >= min_exp else 0

            if overlap >= 0.6 and exp_ok:
                gt[vac_id][res_id] = 3
            elif overlap >= 0.4 and exp_ok:
                gt[vac_id][res_id] = 2
            elif overlap >= 0.2:
                gt[vac_id][res_id] = 1
            else:
                gt[vac_id][res_id] = 0

    return gt


if __name__ == "__main__":
    out_dir = Path(__file__).parent

    resumes  = make_resumes()
    vacancies = make_vacancies()
    gt       = make_ground_truth(vacancies, resumes)

    (out_dir / "resumes.json").write_text(
        json.dumps(resumes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "vacancies.json").write_text(
        json.dumps(vacancies, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "ground_truth.json").write_text(
        json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"✅ Generated {len(resumes)} resumes, {len(vacancies)} vacancies")
    print(f"   Saved to {out_dir}")
