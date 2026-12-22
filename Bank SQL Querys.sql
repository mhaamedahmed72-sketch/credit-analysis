CREATE VIEW dbo.vw_Bank_Q1_OverallApproval
AS
SELECT
    COUNT([application_id]) AS total_applications,
    SUM(CASE WHEN [status] = 'Approved' THEN 1 ELSE 0 END) AS approved_applications,
    CAST(
        100.0 * SUM(CASE WHEN [status] = 'Approved' THEN 1 ELSE 0 END)
        / COUNT([application_id])
        AS DECIMAL(10,2)
    ) AS approval_rate_percentage
FROM dbo.[application]
GO
select * from  dbo.vw_Bank_Q1_OverallApproval
--------------------------------------------------------------------------------------------------------------------------------


CREATE VIEW dbo.vw_Bank_Q1_LoanTypeApproval
AS
SELECT
    product_type,
    COUNT(application_id) AS total_applications,
    SUM(CASE
        WHEN status = 'Approved' THEN 1
        ELSE 0
    END) AS approved_applications,
    CAST(
        100.0 * SUM(CASE
            WHEN status = 'Approved' THEN 1
            ELSE 0
        END)
        / COUNT(application_id)
        AS DECIMAL(10,2)
    ) AS approval_rate_percentage
FROM dbo.[application]
GROUP BY product_type;
select * from  dbo.vw_Bank_Q1_LoanTypeApproval
--------------------------------------------------------------------------------------------------------------------

CREATE VIEW dbo.vw_Bank_Q1_ChannelApproval
AS
SELECT
    application_channel,
    COUNT(application_id) AS total_applications,
    SUM(CASE
        WHEN status = 'Approved' THEN 1
        ELSE 0
    END) AS approved_applications,
    CAST(
        100.0 * SUM(CASE
            WHEN status = 'Approved' THEN 1
            ELSE 0
        END)
        / COUNT(application_id)
        AS DECIMAL(10,2)
    ) AS approval_rate_percentage
FROM dbo.[application]
GROUP BY application_channel;

-----------------------------------------------------------------------------------------------------------------------
CREATE VIEW dbo.vw_Bank_Q2_SegmentRejection
AS
SELECT
    c.customer_segment,
    COUNT(a.application_id) AS total_applications,
    SUM(CASE
        WHEN a.status = 'Approved' THEN 1
        ELSE 0
    END) AS approved_applications,
    CAST(
        100.0 * SUM(CASE
            WHEN a.status = 'Approved' THEN 1
            ELSE 0
        END)
        / COUNT(a.application_id)
        AS DECIMAL(10,2)
    ) AS approval_rate_percentage
FROM dbo.[application] AS a
INNER JOIN dbo.[customers_data] AS c
    ON a.customer_id = c.customer_id
GROUP BY c.customer_segment;

---------------------------------------------------------------------------------------------------------------
CREATE VIEW dbo.vw_Bank_Q3_DefaultRisk
AS
SELECT
    risk_grade,
    COUNT(default_flag) AS defaulted_by_risk_grade
FROM dbo.[loans]
WHERE default_flag = '1'
GROUP BY risk_grade;


-------------------------------------------------------------------------------------------------------------------

CREATE VIEW dbo.vw_Bank_Q3_DefaultPurpose
AS
SELECT
    purpose,
    COUNT(default_flag) AS defaulted_by_purose
FROM dbo.[loans]
WHERE default_flag = '1'
GROUP BY purpose;

-----------------------------------------------------------------------------------------------------------------------


CREATE VIEW dbo.vw_Bank_Q3_DefaultEmployment
AS
SELECT
    c.employment_type,
    COUNT(default_flag) AS defaulted_by_employment
FROM dbo.[loans] AS l
INNER JOIN dbo.[customers_data] AS c
    ON l.customer_id = c.customer_id
WHERE default_flag = '1'
GROUP BY c.employment_type;



