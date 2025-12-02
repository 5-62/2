import requests
from bs4 import BeautifulSoup
import csv
import hashlib
import time
import os
from datetime import datetime
import re
import math

base_url = "https://zhaoshengcx.nefu.edu.cn/f/qa/question/list"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
    "Referer": "https://zhaoshengcx.nefu.edu.cn/f/qa/question",
    "Origin": "https://zhaoshengcx.nefu.edu.cn",
    "X-Requested-With": "XMLHttpRequest",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"
}

# 创建会话对象，保持cookies
session = requests.Session()

# 去重存储
seen_hashes = set()

def clean_text(text):
    """清洗文本内容"""
    if not text:
        return ""
    # 去除HTML标签
    text = re.sub(r'<[^>]+>', '', text)
    # 去除特殊字符和多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_content_hash(content):
    """生成内容哈希值用于去重"""
    return hashlib.md5(content.encode('utf-8')).hexdigest()

def extract_attachments(soup):
    """提取网页中的附件信息"""
    attachments = []
    # 查找所有可能的附件链接
    for link in soup.find_all('a', href=True):
        href = link['href']
        if any(ext in href.lower() for ext in ['.pdf', '.doc', '.docx', '.xls', '.xlsx', '.zip', '.rar']):
            attachments.append({
                'name': link.get_text(strip=True),
                'url': href if href.startswith('http') else f"https://zhaoshengcx.nefu.edu.cn{href}"
            })
    return attachments

def get_page_data(page_no, page_size=10):
    """获取指定页码的数据"""
    data = {
        "pageSize": str(page_size),
        "pageNo": str(page_no),
        "Csrf-Token": "333333333"
    }
    
    try:
        # 添加随机延迟，避免请求过于频繁
        time.sleep(random.uniform(1, 3))
        
        response = session.post(base_url, headers=headers, data=data)
        response.encoding = 'utf-8'
        
        if response.status_code != 200:
            print(f"第 {page_no} 页请求失败，状态码:", response.status_code)
            return []
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # 获取所有问答条目
        items = soup.find_all("li", class_="pageOne")
        
        page_data = []
        
        for item in items:
            # 获取问题
            span = item.find("span", class_="answered")
            span_text = clean_text(span.get_text(strip=True)) if span else ""
            
            # 获取回答
            p_tag = item.find("p", style="text-indent: 2em; text-align: justify;")
            p_text = clean_text(p_tag.get_text(strip=True)) if p_tag else ""
            
            # 获取提问时间
            time_tag = item.find("div", class_="tim")
            time_text = clean_text(time_tag.get_text(strip=True).replace("提问时间：", "")) if time_tag else ""
            
            # 获取查看次数
            see_num_tag = item.find("div", class_="see_num")
            see_num = clean_text(see_num_tag.get_text(strip=True)) if see_num_tag else "0"
            
            # 提取附件
            attachments = extract_attachments(item)
            
            # 生成内容哈希
            content_hash = get_content_hash(f"{span_text}{p_text}{str(attachments)}")
            
            # 去重检查
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            
            url = "https://zhaoshengcx.nefu.edu.cn/f/qa/question/list"
            page_data.append({
                'question': span_text,
                'answer': p_text,
                'time': time_text,
                'views': see_num,
                'url': url,
                'attachments': attachments,
                'hash': content_hash,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        return page_data
    
    except Exception as e:
        print(f"获取第 {page_no} 页数据时出错: {str(e)}")
        return []

def get_total_pages():
    """获取总页数"""
    try:
        response = session.get("https://zhaoshengcx.nefu.edu.cn/f/qa/question", headers=headers)
        response.encoding = 'utf-8'
        
        if response.status_code != 200:
            print("获取总页数失败，状态码:", response.status_code)
            return 1
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # 从分页控件中获取总页数
        pagination = soup.find("ul", class_="paging")
        if pagination:
            last_page_link = pagination.find("a", text="尾页»")
            if last_page_link and "page(10,10" in last_page_link.get("href", ""):
                return 10
            
            page_links = pagination.find_all("a")
            if page_links:
                try:
                    # 获取最后一个数字页码
                    last_num = max(int(link.text) for link in page_links if link.text.isdigit())
                    return last_num
                except ValueError:
                    pass
        
        # 默认返回10页（根据页面显示）
        return 10
        
    except Exception as e:
        print("获取总页数时出错:", str(e))
        return 10

def calculate_page_number(id):
    """根据ID计算页数，每10个ID为一页"""
    return math.ceil(id / 10)

def save_to_csv(data, filename):
    """保存数据到CSV文件"""
    file_exists = os.path.isfile(filename)
    
    with open(filename, 'a', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["id", "页数", "提问时间", "查看次数", "问题", "回答", "URL", "附件数量", "附件列表", "内容哈希", "抓取时间"])
        
        for idx, item in enumerate(data, start=1):
            attachments_str = "; ".join([f"{a['name']}({a['url']})" for a in item['attachments']])
            writer.writerow([
                idx,
                calculate_page_number(idx),
                item['time'],
                item['views'],
                item['question'],
                item['answer'],
                item['url'],
                len(item['attachments']),
                attachments_str,
                item['hash'],
                item['timestamp']
            ])

def periodic_crawler(interval_hours=24, max_runs=None):
    """周期性爬虫"""
    run_count = 0
    while True:
        if max_runs and run_count >= max_runs:
            break
            
        print(f"\n开始第 {run_count + 1} 次爬取，时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        all_data = []
        total_pages = get_total_pages()
        print(f"共发现 {total_pages} 页数据，开始爬取...")
        
        for page_no in range(1, total_pages + 1):
            print(f"正在爬取第 {page_no} 页...")
            page_data = get_page_data(page_no)
            all_data.extend(page_data)
            print(f"第 {page_no} 页爬取完成，获取到 {len(page_data)} 条数据")
            time.sleep(1)  # 礼貌性延迟
        
        if all_data:
            filename = f"nefu_qa_{datetime.now().strftime('%Y%m%d')}.csv"
            save_to_csv(all_data, filename)
            print(f"共抓取 {len(all_data)} 条数据，已保存到 {filename} 文件。")
        else:
            print("本次爬取未获取到新数据。")
        
        run_count += 1
        if max_runs is None or run_count < max_runs:
            print(f"等待 {interval_hours} 小时后进行下一次爬取...")
            time.sleep(interval_hours * 3600)

def main():
    print("选择运行模式:")
    print("1. 单次爬取")
    print("2. 周期性爬取")
    choice = input("请输入选项(1/2): ")
    
    if choice == "1":
        all_data = []
        total_pages = get_total_pages()
        print(f"共发现 {total_pages} 页数据，开始爬取...")
        
        for page_no in range(1, total_pages + 1):
            print(f"正在爬取第 {page_no} 页...")
            page_data = get_page_data(page_no)
            all_data.extend(page_data)
            print(f"第 {page_no} 页爬取完成，获取到 {len(page_data)} 条数据")
            time.sleep(1)
        
        if all_data:
            filename = "nefu_qa_single_run.csv"
            save_to_csv(all_data, filename)
            print(f"共抓取 {len(all_data)} 条数据，已保存到 {filename} 文件。")
        else:
            print("未获取到任何数据。")
    elif choice == "2":
        interval = int(input("请输入爬取间隔时间(小时): "))
        max_runs = input("请输入最大爬取次数(留空表示无限): ")
        periodic_crawler(
            interval_hours=interval,
            max_runs=int(max_runs) if max_runs else None
        )
    else:
        print("无效选项，程序退出。")

if __name__ == "__main__":
    import random
    main()
    input("按任意键退出...")