test_set = [
    {
        "question": "What was Apple's total revenue in 2023?",
        "ground_truth": "Apple's total revenue in 2023 was $383.3 billion."
    },
    {
        "question": "What was Apple's net income in 2023?",
        "ground_truth": "Apple's net income in 2023 was $97.0 billion."
    },
    {
        "question": "What was Apple's total revenue in 2022?",
        "ground_truth": "Apple's total revenue in 2022 was $394.3 billion."
    },
    {
        "question": "What was Apple's net income in 2022?",
        "ground_truth": "Apple's net income in 2022 was $99.8 billion."
    },
    {
        "question": "What was Apple's iPhone revenue in 2023?",
        "ground_truth": "Apple's iPhone revenue in 2023 was $200.6 billion."
    },
    {
        "question": "What was Apple's Services revenue in 2023?",
        "ground_truth": "Apple's Services revenue in 2023 was $85.2 billion."
    },
    {
        "question": "What was Apple's Mac revenue in 2023?",
        "ground_truth": "Apple's Mac revenue in 2023 was $29.4 billion."
    },
    {
        "question": "What was Apple's iPad revenue in 2023?",
        "ground_truth": "Apple's iPad revenue in 2023 was $28.3 billion."
    },
    {
        "question": "What was Apple's Wearables revenue in 2023?",
        "ground_truth": "Apple's Wearables, Home and Accessories revenue in 2023 was $39.8 billion."
    },
    {
        "question": "How many employees did Apple have in 2023?",
        "ground_truth": "Apple had approximately 161,000 full-time equivalent employees as of September 2023."
    },
    {
        "question": "What was Apple's gross margin in 2023?",
        "ground_truth": "Apple's gross margin in 2023 was 44.1%."
    },
    {
        "question": "What was Apple's revenue from Americas in 2023?",
        "ground_truth": "Apple's revenue from the Americas in 2023 was $162.1 billion."
    },
    {
        "question": "What was Apple's revenue from Europe in 2023?",
        "ground_truth": "Apple's revenue from Europe in 2023 was $94.3 billion."
    },
    {
        "question": "What was Apple's revenue from China in 2023?",
        "ground_truth": "Apple's revenue from Greater China in 2023 was $72.6 billion."
    },
    {
        "question": "What was Apple's capital expenditure in 2023?",
        "ground_truth": "Apple's capital expenditure in 2023 was $10.7 billion."
    },
    {
        "question": "What was Apple's research and development expense in 2023?",
        "ground_truth": "Apple's research and development expense in 2023 was $29.9 billion."
    },
    {
        "question": "What was Apple's operating income in 2023?",
        "ground_truth": "Apple's operating income in 2023 was $114.3 billion."
    },
    {
        "question": "What was Apple's cash and cash equivalents in 2023?",
        "ground_truth": "Apple's cash and cash equivalents at end of 2023 was $29.9 billion."
    },
    {
        "question": "What was Apple's total debt in 2023?",
        "ground_truth": "Apple's total term debt in 2023 was $109.6 billion."
    },
    {
        "question": "What was Apple's dividend per share in 2023?",
        "ground_truth": "Apple paid dividends of $0.94 per share in 2023."
    }
]

if __name__ == "__main__":
    print(f"Test set size: {len(test_set)} questions")
    for i, item in enumerate(test_set):
        print(f"{i+1}. {item['question']}")