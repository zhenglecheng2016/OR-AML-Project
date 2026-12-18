import pandas as pd
from collections import Counter
import numpy as np
import scipy
import matplotlib.pyplot as plt
from sklearn.metrics import top_k_accuracy_score

# max_num_nodes = 5000
max_num_nodes = 30000

def load_transaction_data(file_path, k=None):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    cleaned_lines = []
    count = 0  # Track the number of valid lines read
    for line in lines:
        line = line.strip()
        if (
                not line.startswith("BEGIN LAUNDERING ATTEMPT")
                and not line.startswith("END LAUNDERING ATTEMPT")
                and line
        ):
            cleaned_lines.append(line)
            count += 1

        # Stop reading once k lines are reached
        if k is not None and count >= k:
            break

    # Define the correct column names
    columns = [
        "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
        "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
        "Payment Format", "Is Laundering"
    ]

    # Convert to DataFrame
    df = pd.DataFrame([line.split(",") for line in cleaned_lines], columns=columns)

    # Convert data types
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["From Bank"] = pd.to_numeric(df["From Bank"], errors='coerce')
    df["To Bank"] = pd.to_numeric(df["To Bank"], errors='coerce')
    df["Amount Received"] = pd.to_numeric(df["Amount Received"], errors='coerce')
    df["Amount Paid"] = pd.to_numeric(df["Amount Paid"], errors='coerce')
    df["Is Laundering"] = df["Is Laundering"].astype(int)

    # Get a unique list of banks
    unique_banks = set(df["From Bank"]).union(set(df["To Bank"]))
    unique_accounts = set(df["From Account"]).union(set(df["To Account"]))
    return df, list(unique_banks), list(unique_accounts)


## we use HI-Small_patterns.txt.txt to reduce the number of transaction records in HI-Small_Trans.csv
def reduce_transactions_records():
    df_pattern, unique_banks, unique_accounts = load_transaction_data('./HI-Small_patterns.txt.txt', k=990)
    df = pd.read_csv("./HI-Small_Trans.csv")
    # Convert 'From Bank' and 'To Bank' columns to numeric values for consistency
    df["From Bank"] = pd.to_numeric(df["From Bank"], errors='coerce')
    df["To Bank"] = pd.to_numeric(df["To Bank"], errors='coerce')

    columns = ["Timestamp", "From Bank", "From Account", "To Bank", "To Account",
        "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
        "Payment Format", "Is Laundering"]

    # Filter the dataframe to keep only transactions where 'From Bank' or 'To Bank' appears in unique_banks
    filtered_df = df[df["From Bank"].isin(unique_banks) | df["To Bank"].isin(unique_banks)]
    filtered_df.columns = columns

    # Compute frequency of each bank using Counter
    bank_freq = Counter(df['From Bank'])

    # Get the top 300 banks by frequency
    top_300_banks = [bank for bank, _ in bank_freq.most_common(500)]

    combined_banks = list(set(top_300_banks).union(set(unique_banks)))
    print('There are {} unique banks in total'.format(len(combined_banks)))

    # filter out the records whose 'From Bank' does not appear in combined_banks
    filtered_df = filtered_df[filtered_df['From Bank'].isin(combined_banks)]

    # filter out
    account_list = list(unique_accounts)
    index_list = []
    k = len(account_list)
    for i in range(len(filtered_df['From Account'])):
        if k < max_num_nodes and filtered_df['From Account'].iloc[i] not in account_list:
            account_list.append(filtered_df['From Account'].iloc[i])
            index_list.append(i)
            k += 1
            if filtered_df['To Account'].iloc[i] not in account_list:
                account_list.append(filtered_df['To Account'].iloc[i])
                k += 1
        elif k> max_num_nodes or filtered_df['From Account'].iloc[i] in account_list:
            index_list.append(i)
            if k < max_num_nodes and filtered_df['To Account'].iloc[i] not in account_list:
                account_list.append(filtered_df['To Account'].iloc[i])
                k += 1
    filtered_df =  filtered_df[ filtered_df['From Account'].isin(account_list)]

    # Optionally, save the filtered transactions to a new CSV file
    filtered_df.to_csv("filtered_transactions_1.csv", index=False)

def change_attributes():
    df = pd.read_csv("./HI-Small_Trans.csv")
    df = df.rename(columns={"Account": "From Account", "Account.1": "To Account"})
    print('Total number of node is ', max_num_nodes, ' and number of anomalies is ', df['Is Laundering'].sum())
    currency_exchange = {'Australian Dollar': 0.61, 'Bitcoin': 83791.64, 'Brazil Real': 0.174, 'Canadian Dollar': 0.70,
                         'Euro': 1.10, 'Mexican Peso': 0.049, 'Ruble': 0.012, 'Rupee': 0.012, 'Saudi Riyal': 0.27,
                         'Shekel': 0.27,
                         'Swiss Franc': 1.16, 'UK Pound': 1.29, 'US Dollar': 1, 'Yen': 0.0069, 'Yuan': 0.14}
    df['Timestamp'] = pd.to_datetime(df['Timestamp']).astype(int) // 10 ** 9
    # Convert currencies using mapping
    df['Amount Received'] = df['Amount Received'] * df['Receiving Currency'].map(currency_exchange)
    df['Amount Paid'] = df['Amount Paid'] * df['Payment Currency'].map(currency_exchange)
    df = df.drop(['Receiving Currency', 'Payment Currency'], axis=1)
    df_payment_format = pd.get_dummies(df, columns=['Payment Format'], dtype='int')
    df_payment_format.to_csv("new_transactions.csv", index=False)


def extract_feature_for_each_account(df):
    # Convert Unix timestamp to date
    df['Date'] = pd.to_datetime(df['Timestamp'], unit='s').dt.date

    # Group by 'From Account' and date, sum amounts
    daily_amount_received = df.groupby(['From Account', 'Date'])['Amount Received'].sum()
    daily_amount_paid = df.groupby(['To Account', 'Date'])['Amount Paid'].sum()

    ## we may add the payment format later.
    # Payment_Format_ACH_from = df.groupby(['From Account'])['Payment Format_ACH'].sum()
    # Payment_Format_ACH_to = df.groupby(['To Account'])['Payment Format_ACH'].sum()
    # Payment_format = dict()
    # for i in range(len(Payment_Format_ACH_from)):
    #     Payment_format[Payment_Format_ACH_from[i, 0]] = Payment_Format_ACH_from[i, 1]
    # for i in range(len(Payment_Format_ACH_from)):
    #     if Payment_Format_ACH_to[i, 0] not in Payment_format:
    #         Payment_format[Payment_Format_ACH_to[i, 0]] = Payment_Format_ACH_to[i, 1]
    #     else:
    #         Payment_format[Payment_Format_ACH_to[i, 0]] += Payment_Format_ACH_to[i, 1]
    result_list = dict()
    min_date = df['Date'].min()
    max_date = df['Date'].max()
    max_days = (max_date - min_date).days + 1
    
    ## group by received amount
    for customer, group in daily_amount_received.groupby(level=0):
        # Sort by date within customer
        group = group.sort_index(level=1)

        # Generate a complete range of dates for this customer (from the min to the max date)
        all_dates = pd.date_range(start=min_date, end=max_date, freq='D').date

        # Reset the index so we can reindex based on the 'Date' level only
        group = group.reset_index(level='Date')

        # Reindex on 'Date' level only
        group = group.set_index('Date').reindex(all_dates, fill_value=0)

        # After reindexing, we set the 'From Account' back as the index
        group['From Account'] = customer  # Reassign 'From Account' for each group
        group = group.set_index('From Account', append=True)

        # Replace NaN values with 0 if there are any (for safety)
        result = group.fillna(0)

        cumulative_sum = np.cumsum(result.values.reshape(-1, 1)) * - 1
        result_list[customer] = cumulative_sum

    ## group by paid amount
    for customer, group in daily_amount_paid.groupby(level=0):
        # Sort by date within customer
        group = group.sort_index(level=1)

        # Generate a complete range of dates for this customer (from the min to the max date)
        all_dates = pd.date_range(start=min_date, end=max_date, freq='D').date

        # Reset the index so we can reindex based on the 'Date' level only
        group = group.reset_index(level='Date')

        # Reindex on 'Date' level only
        group = group.set_index('Date').reindex(all_dates, fill_value=0)

        # After reindexing, we set the 'From Account' back as the index
        group['To Account'] = customer  # Reassign 'From Account' for each group
        group = group.set_index('To Account', append=True)

        # Replace NaN values with 0 if there are any (for safety)
        result = group.fillna(0)

        cumulative_sum = np.cumsum(result.values.reshape(-1, 1))
        if customer not in result_list:
            result_list[customer] = cumulative_sum
        else:
            result_list[customer] += cumulative_sum

        # Combine all customer groups into one DataFrame
    rolling_cols = [f'{n}_day' for n in range(1, max_days + 1)]
    result = [[key] + items.tolist() for key, items in result_list.items()]
    result_df = pd.DataFrame(np.array(result), columns=['Account ID'] + rolling_cols)
    return result_df

def main():
    df = pd.read_csv("new_transactions.csv")
    feature = extract_feature_for_each_account(df).values
    account_feature = dict()
    for i in range(len(feature)):
        account_id = feature[i][0]
        account_feature[account_id] = feature[i][1:]
    account_to_idx_dict = dict()
    idx_to_account_dict = dict()
    unique_accounts = set(df['From Account']).union(set(df['To Account']))
    adjacency_matrix = np.zeros((len(unique_accounts), len(unique_accounts)))
    account_idx = 0
    label = dict()
    for i in range(len(df['From Account'])):
        # update the account_to_idx_dict
        if df['From Account'].iloc[i] not in account_to_idx_dict:
            account_to_idx_dict[df['From Account'].iloc[i]] = account_idx
            idx_to_account_dict[str(account_idx)] = df['From Account'].iloc[i]
            account_idx += 1
        if df['To Account'].iloc[i] not in account_to_idx_dict:
            account_to_idx_dict[df['To Account'].iloc[i]] = account_idx
            idx_to_account_dict[str(account_idx)] = df['To Account'].iloc[i]
            account_idx += 1
        if df['From Account'].iloc[i] not in label:
            label[df['From Account'].iloc[i]] = df['Is Laundering'].iloc[i]
        else:
            # if this account was normal at previous but now is labeled as anomaly, we label it as anomaly.
            if df['Is Laundering'].iloc[i] > label[df['From Account'].iloc[i]]:
                label[df['From Account'].iloc[i]] = 1
        if df['To Account'].iloc[i] not in label:
            label[df['To Account'].iloc[i]] = df['Is Laundering'].iloc[i]
        else:
            # if this account was normal at previous but now is labeled as anomaly, we label it as anomaly.
            if df['Is Laundering'].iloc[i] > label[df['To Account'].iloc[i]]:
                label[df['To Account'].iloc[i]] = 1
        # update the adjacency matrix
        from_idx = account_to_idx_dict[df['From Account'].iloc[i]]
        to_idx = account_to_idx_dict[df['To Account'].iloc[i]]
        adjacency_matrix[from_idx, to_idx] += 1
        adjacency_matrix[to_idx, from_idx] += 1
        adjacency_matrix[from_idx, from_idx] += 1
        adjacency_matrix[to_idx, to_idx] += 1

    _, _, anomalous_accounts = load_transaction_data('./HI-Small_patterns.txt.txt', k=300)
    print('number of anomalous_accounts: ', len(anomalous_accounts))
    ## check node degree and filer it out if its degree is too low.
    import copy
    adj = copy.deepcopy(adjacency_matrix)
    adj[adjacency_matrix != 0] = 1
    node_degrees = adj.sum(axis=1)
    # Step 1: Filter out nodes with degree less than 3
    valid_node_indices = [i for i, degree in enumerate(node_degrees) if degree >= 3]
    print('Number of valid nodes: ', len(valid_node_indices))
    # Step 2: Check for anomalous accounts and keep only the nodes that appear in anomalous_accounts
    result_indices = []
    for account in anomalous_accounts:
        result_indices.append(account_to_idx_dict[account])
    result_indices = result_indices + valid_node_indices
    y = []
    for i in range(len(label)):
        y.append(label[idx_to_account_dict[str(i)]])
    print('Shape of account feature: ', len(account_feature))
    print('Shape of adjacency matrix: ', adjacency_matrix.shape)
    print('Number of unique accounts: ', len(account_to_idx_dict))
    print('Number of label: ', len(y))


    result_indices = list(set(result_indices))
    y = np.array(y)
    # we filter out the nodes whose degree is less than 3
    new_account_features = dict()
    for idx in result_indices:
        account_name = idx_to_account_dict[str(idx)]
        new_account_features[account_name] = account_feature[account_name]
    y = y[result_indices]
    adjacency_matrix = adjacency_matrix[result_indices,:][:, result_indices]

    # Filter and rebuild the dictionaries
    # Step 1: Filter valid accounts and re-index
    filtered_accounts = [idx_to_account_dict[str(i)] for i in result_indices]

    # Step 2: Rebuild mappings with new contiguous indices
    account_to_index_dict = {acct: new_idx for new_idx, acct in enumerate(filtered_accounts)}
    index_to_account_dict = {str(new_idx): acct for acct, new_idx in account_to_index_dict.items()}

    print('Shape of account feature: ', len(new_account_features))
    print('Shape of adjacency matrix: ', adjacency_matrix.shape)
    print('Number of unique accounts: ', len(account_to_index_dict))
    print('Number of label: ', len(y))
    feature_matrix = []
    for i in range(len(new_account_features)):
        account_name = index_to_account_dict[str(i)]
        feature_matrix.append(new_account_features[account_name])
    feature_matrix = np.array(feature_matrix)
    my_dict = {'feats': feature_matrix, 'adj': adjacency_matrix, 'label': y}
    scipy.io.savemat('my_data.mat', my_dict)
    scipy.io.savemat('account_to_idx_dict.mat', account_to_index_dict)
    scipy.io.savemat('idx_to_account_dict.mat', index_to_account_dict)
    df = pd.read_csv("filtered_transactions.csv")
    filtered_df = df[
        df['From Account'].isin(account_to_index_dict.keys()) &
        df['To Account'].isin(account_to_index_dict.keys())
        ]
    filtered_df.to_csv("new_filtered_transaction.csv", index=False)
    # check_validity(account_to_index_dict, new_account_features)


def split_graph():
    import random
    from collections import defaultdict

    df = pd.read_csv("new_transactions.csv")

    unique_accounts = set(df['From Account']).union(set(df['To Account']))
    unique_banks = set(df['From Bank']).union(set(df['To Bank']))
    print('Number of unique accounts: ', len(unique_accounts))
    # Example input: N accounts and M banks
    N = len(unique_accounts)  # Number of accounts
    M = len(unique_banks)  # Number of banks

    # Each account belongs to one bank, with 'bank_id' indicating the bank it belongs to
    accounts = [i for i in range(N)]
    banks = [i for i in range(M)]  # Bank list (one for each bank)
    bank_assignment = dict()

    for i in range(len(df['From Account'])):
        from_bank = df['From Bank'].iloc[i]
        from_account =  df['From Account'].iloc[i]
        to_bank = df['To Bank'].iloc[i]
        to_account = df['To Account'].iloc[i]
        if from_account not in bank_assignment:
            bank_assignment[from_account] = from_bank
        if to_account not in bank_assignment:
            bank_assignment[to_account] = to_bank
    print(len(bank_assignment))
    # Group accounts by their respective banks
    bank_to_accounts = defaultdict(list)
    for account, bank in bank_assignment.items():
        bank_to_accounts[bank].append(account)

    # Shuffle the banks to ensure randomness
    banks = list(bank_to_accounts.keys())
    random.shuffle(banks)

    # Split the banks into two groups while keeping account balance as equal as possible
    group_1_banks = []
    group_2_banks = []
    group_1_accounts = []
    group_2_accounts = []

    # Split the banks and their accounts
    for bank in banks:
        accounts_in_bank = bank_to_accounts[bank]

        # If the number of accounts in group 1 is less than group 2, add this bank to group 1
        if len(group_1_accounts) <= len(group_2_accounts):
            group_1_banks.append(bank)
            group_1_accounts.extend(accounts_in_bank)
        else:
            group_2_banks.append(bank)
            group_2_accounts.extend(accounts_in_bank)

    # Output the result
    print("Group 1:")
    print("Banks:", group_1_banks)
    # print("Accounts:", group_1_accounts)
    print('shape of accounts: ', len(group_1_banks))

    print("\nGroup 2:")
    print("Banks:", group_2_banks)
    # print("Accounts:", group_2_accounts)
    print('shape of accounts: ', len(group_2_banks))


def check_validity(account_to_idx, feat ):
    # account_to_idx = scipy.io.loadmat("account_to_idx_dict.mat")
    # # idx_to_account = scipy.io.loadmat("idx_to_account_dict.mat")
    # graph = scipy.io.loadmat("my_data.mat")
    # feat = graph['feats']
    Flag = True
    ## check new_filtered_transactions.csv if 'From Account' and 'To Account' are in account_to_idx dictionary
    df = pd.read_csv("new_filtered_transaction.csv")
    for i in range(len(df['From Account'])):
        if df['From Account'].iloc[i] not in account_to_idx:
            Flag = False
        if df['To Account'].iloc[i] not in account_to_idx:
            Flag = False
    if not Flag:
        print('Find new account that is not in the extracted graph.')
        return Flag

    # for i in range(len(df['From Account'])):
    #     if df['From Account'].iloc[i] not in feat:
    #         print('Find new from-account ({}) that is not in the extracted graph.'.format(df['From Account'].iloc[i]))
    #         Flag = False
    #     if df['To Account'].iloc[i] not in feat:
    #         print('Find new to-account ({}) that is not in the extracted graph.'.format(df['From Account'].iloc[i]))
    #         Flag = False
    # if not Flag:
    #     print('Find new account that is not in the extracted graph.')
    #     return Flag

    ## check if anomalies in HI-Small_patterns are in account_to_idx dictinoary.
    _, _, anomalous_accounts = load_transaction_data('./HI-Small_patterns.txt.txt', k=300)
    for account in anomalous_accounts:
        if account not in account_to_idx:
            Flag = False
            break
    if not Flag:
        print('Not all anomalous accounts are in the extracted graph.')
        return Flag

    ## print graph
    # print('Number of anomalies: ' , graph['label'].sum())
    return True

# def extract_two_graphs():
#     entire_graph = scipy.io.loadmat('my_data.mat')
#     graph_idx = scipy.io.loadmat('my_data_split.mat')
#     entire_graph['feats'] = np.array(entire_graph['feats'], dtype=float)
#     import sklearn
#     entire_graph['feats'] = sklearn.preprocessing.normalize(entire_graph['feats'], norm='l2')
#     # min_value = entire_graph['feats'].min()
#     # max_value = entire_graph['feats'].max()
#     # entire_graph['feats'] = (entire_graph['feats'] - min_value)/(max_value - min_value)
#     graph_idx_1 = graph_idx['g1_nodes'][0]
#     graph_idx_2 = graph_idx['g2_nodes'][0]
#     graph_1 = {'feats': entire_graph['feats'][graph_idx_1], 'adj': entire_graph['adj'][graph_idx_1,:][:, graph_idx_1],
#                'label': entire_graph['label'][0][graph_idx_1]}
#     graph_2 = {'feats': entire_graph['feats'][graph_idx_2], 'adj': entire_graph['adj'][graph_idx_2, :][:, graph_idx_2],
#                'label': entire_graph['label'][0][graph_idx_2]}
#     scipy.io.savemat('graph1.mat', graph_1)
#     scipy.io.savemat('graph2.mat', graph_2)


def normalization():
    entire_graph = scipy.io.loadmat('my_data.mat')
    # graph_idx = scipy.io.loadmat('my_data_split.mat')
    entire_graph['feats'] = np.array(entire_graph['feats'], dtype=float)
    import sklearn
    entire_graph['feats'] = sklearn.preprocessing.normalize(entire_graph['feats'], norm='l2')
    # min_value = entire_graph['feats'].min()
    # max_value = entire_graph['feats'].max()
    # entire_graph['feats'] = (entire_graph['feats'] - min_value)/(max_value - min_value)
    # graph_idx_1 = graph_idx['g1_nodes'][0]
    # graph_idx_2 = graph_idx['g2_nodes'][0]
    # graph_1 = {'feats': entire_graph['feats'][graph_idx_1],
    #            'adj': entire_graph['adj'][graph_idx_1, :][:, graph_idx_1],
    #            'label': entire_graph['label'][0][graph_idx_1]}
    # graph_2 = {'feats': entire_graph['feats'][graph_idx_2],
    #            'adj': entire_graph['adj'][graph_idx_2, :][:, graph_idx_2],
    #            'label': entire_graph['label'][0][graph_idx_2]}
    scipy.io.savemat('my_graph.mat', entire_graph)

if __name__ == '__main__':
    reduce_transactions_records()
    # change_attributes()
    # main()
    # extract_two_graphs()
    # normalization()



