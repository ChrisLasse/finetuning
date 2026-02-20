import time
import os
from stat import S_ISDIR, S_ISREG

def dir_exists(ssh, path):
    sftp = ssh.open_sftp()
    try:
        sftp.stat(path)
        return True
    except FileNotFoundError:
        return False
    finally:
        sftp.close()
        
def dir_exists_wait(ssh, path):
    sftp = ssh.open_sftp()
    while True:
        try:
            sftp.stat(path)
            fin = True
        except FileNotFoundError:
            fin = False
        if fin:
            break
        else:
            print( f'{path} doesnt exist yet' )
            time.sleep(2)
    sftp.close()

def get_dir(sftp, remote_dir, local_dir):
    if not os.path.exists(local_dir):
        os.makedirs(local_dir)

    for item in sftp.listdir_attr(remote_dir):
        remote_path = f"{remote_dir}/{item.filename}"
        local_path = os.path.join(local_dir, item.filename)

        if S_ISDIR(item.st_mode):
            get_dir(sftp, remote_path, local_path)
        elif S_ISREG(item.st_mode):
            sftp.get(remote_path, local_path)

