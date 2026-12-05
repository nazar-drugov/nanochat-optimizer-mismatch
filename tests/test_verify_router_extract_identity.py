import pytest
from scripts.verify_router_extract_identity import verify

HEADER='state_id,checkpoint_path,checkpoint_inode,checkpoint_device,learning\n'
ROW='abc,/shared/f.npz,123,46,0.1\n'


def test_only_device_can_differ(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    a.write_text(HEADER+ROW)
    b.write_text(HEADER+ROW.replace(',46,',',57,'))
    assert verify(a,b)==1


@pytest.mark.parametrize('changed', [ROW.replace('abc','xyz'),ROW.replace('123','124'),
    ROW.replace('/shared/f','/shared/g'),ROW.replace('0.1','0.10001'),
    ROW.replace(',46,',',x,'),ROW.rstrip()+',extra\n',ROW.rsplit(',',1)[0]+'\n','',ROW+ROW])
def test_fail_closed(tmp_path,changed):
    a,b=tmp_path/'a',tmp_path/'b';a.write_text(HEADER+ROW);b.write_text(HEADER+changed)
    with pytest.raises(ValueError):verify(a,b)


def test_schema_and_empty(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';a.write_text(HEADER);b.write_text(HEADER)
    with pytest.raises(ValueError):verify(a,b)
    a.write_text(HEADER+ROW);b.write_text(HEADER.replace('learning','forgetting')+ROW)
    with pytest.raises(ValueError):verify(a,b)
