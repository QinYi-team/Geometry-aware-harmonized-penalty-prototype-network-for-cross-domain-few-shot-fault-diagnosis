import os
root_dir = os.getcwd()

def get_file(root_path):
    file_list = os.listdir(path=root_path)
    file_list = [os.path.join(root_path, f) for f in file_list]
    assert len(file_list) == 1, 'There are {} files in [{}]'.format(len(file_list), root_path)  #
    return file_list[0]


'''
CWRU
'''
NC = get_file(os.path.join(root_dir, r'Dataset/CWRU/NC'))
IF = get_file(os.path.join(root_dir, r'Dataset/CWRU/IF'))
OF = get_file(os.path.join(root_dir, r'Dataset/CWRU/OF'))
BF = get_file(os.path.join(root_dir, r'Dataset/CWRU/BF'))

CWRU = [NC, IF, OF, BF]


'''
SEU
'''
NC1 = get_file(os.path.join(root_dir, r'Dataset/SEU/health'))
IF1 = get_file(os.path.join(root_dir, r'Dataset/SEU/inner'))
OF1 = get_file(os.path.join(root_dir, r'Dataset/SEU/outer'))
BF1 = get_file(os.path.join(root_dir, r'Dataset/SEU/ball'))
COMF = get_file(os.path.join(root_dir, r'Dataset/SEU/comb'))

SEU = [NC1, IF1, OF1, BF1, COMF]
